//! Stateful caches for incremental autoregressive decoding:
//!
//! * [`KvCache`]: pre-allocated in-place dense key/value cache (`slice_set`, zero per-token
//!   reallocation).
//! * [`SlidingWindowCache`]: bounded-memory sliding-window cache with optional StreamingLLM sink
//!   tokens.
//! * [`MlaCache`]: compressed latent KV cache for Multi-Latent Attention (DeepSeek-V2/V3 style),
//!   storing only the low-rank latent `c_kv` (and optional decoupled RoPE keys).
//! * [`RecurrentCache`]: constant-memory `O(d²)` running state for causal linear-time attention
//!   (`LinearAttention`, `PerformerAttention`, `TaylorSeriesLinearAttn`).

use candle_core::{D, DType, Device, Result, Tensor};

use crate::linear::{DEFAULT_LINEAR_CHUNK_SIZE, chunkwise_causal_linear_with_state};
use crate::utils::mm;

/// Interface for attention layers that support incremental (prefill + decode) inference with a
/// persistent cache.
pub trait CachedAttention {
    /// Cache state carried across prefill and decode calls.
    type Cache;

    /// Create an empty cache sized for up to `max_seq_len` tokens (`0` enables dynamic growth
    /// where applicable; fixed-size recurrent caches ignore `max_seq_len`).
    fn new_cache(&self, max_seq_len: usize) -> Result<Self::Cache>;

    /// Run a prefill or decode chunk `x: (b, n, dim)`, updating `cache` in place.
    ///
    /// `mask`, when present, is a `(b, n)` `u8` keep-mask for the **new** tokens in `x`.
    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor>;
}

/// Pre-allocated dense KV cache updated in-place via `slice_set`.
///
/// Buffers are allocated lazily on the first [`Self::append`] call (matching the batch size,
/// head count, dtype and device of the incoming tensors). Calling [`Self::reset`] rewinds the
/// cursor to `0` while keeping the allocated buffers for reuse across requests.
#[derive(Debug, Clone)]
pub struct KvCache {
    max_seq_len: usize,
    dynamic: bool,
    seq_len: usize,
    k: Option<Tensor>,
    v: Option<Tensor>,
    mask: Option<Tensor>,
}

impl KvCache {
    /// Create a cache pre-allocated for `max_seq_len` tokens. Pass `0` for dynamic capacity
    /// (grows geometrically as needed).
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            dynamic: max_seq_len == 0,
            seq_len: 0,
            k: None,
            v: None,
            mask: None,
        }
    }

    /// Number of tokens currently cached.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Configured capacity (`0` if dynamic and not yet allocated).
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Rewind the sequence cursor to `0` without freeing the pre-allocated KV buffers.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.mask = None;
    }

    /// Drop all allocated buffers and reset the sequence cursor to `0`.
    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.k = None;
        self.v = None;
        self.mask = None;
        if self.dynamic {
            self.max_seq_len = 0;
        }
    }

    fn ensure_capacity(
        &mut self,
        b: usize,
        kv_heads: usize,
        d: usize,
        need: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<()> {
        if !self.dynamic && need > self.max_seq_len {
            candle_core::bail!(
                "KvCache overflow: need {need} tokens, capacity is {}",
                self.max_seq_len
            );
        }
        let target_cap = if self.dynamic {
            need.next_power_of_two().max(64)
        } else {
            self.max_seq_len
        };
        let needs_alloc = match &self.k {
            None => true,
            Some(buf) => {
                let (eb, eh, ecap, ed) = buf.dims4()?;
                if eb != b || eh != kv_heads || ed != d || buf.dtype() != dtype {
                    candle_core::bail!(
                        "KvCache tensor mismatch: cache has ({eb}, {eh}, _, {ed}) {:?}, got ({b}, {kv_heads}, _, {d}) {dtype:?}",
                        buf.dtype()
                    );
                }
                ecap < need
            }
        };
        if needs_alloc {
            let new_k = Tensor::zeros((b, kv_heads, target_cap, d), dtype, device)?;
            let new_v = Tensor::zeros((b, kv_heads, target_cap, d), dtype, device)?;
            if self.seq_len > 0
                && let (Some(old_k), Some(old_v)) = (&self.k, &self.v)
            {
                new_k.slice_set(&old_k.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
                new_v.slice_set(&old_v.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
            }
            self.k = Some(new_k);
            self.v = Some(new_v);
            if self.dynamic {
                self.max_seq_len = target_cap;
            }
        }
        Ok(())
    }

    /// Append `k`, `v` of shape `(b, kv_heads, n, d)` and return views `(k_all, v_all)` of shape
    /// `(b, kv_heads, prev_len + n, d)`.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, kv_heads, n, d) = k.dims4()?;
        let (vb, vh, vn, vd) = v.dims4()?;
        if (b, kv_heads, n, d) != (vb, vh, vn, vd) {
            candle_core::bail!("KvCache::append shape mismatch: k {k:?} vs v {v:?}");
        }
        let new_len = self.seq_len + n;
        self.ensure_capacity(b, kv_heads, d, new_len, k.dtype(), k.device())?;
        let k_buf = self
            .k
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("KvCache buffer not initialized"))?;
        let v_buf = self
            .v
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("KvCache buffer not initialized"))?;
        if n > 0 {
            let k_src = if k.is_contiguous() {
                k.clone()
            } else {
                k.contiguous()?
            };
            let v_src = if v.is_contiguous() {
                v.clone()
            } else {
                v.contiguous()?
            };
            k_buf.slice_set(&k_src, 2, self.seq_len)?;
            v_buf.slice_set(&v_src, 2, self.seq_len)?;
        }
        self.seq_len = new_len;
        Ok((k_buf.narrow(2, 0, new_len)?, v_buf.narrow(2, 0, new_len)?))
    }

    /// Append an optional `(b, n)` key mask for the newly added `n` tokens, returning the full
    /// `(b, prev_len + n)` mask if any chunk has supplied a mask.
    ///
    /// Call this *before* [`Self::append`] (or pass `prev_len` matching the state before `append`).
    pub(crate) fn append_mask_for_step(
        &mut self,
        b: usize,
        prev_len: usize,
        n: usize,
        mask: Option<&Tensor>,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        let total = prev_len + n;
        if self.mask.is_none() && mask.is_none() {
            return Ok(None);
        }
        let step_mask = match mask {
            Some(m) => {
                let (mb, mn) = m.dims2()?;
                if mb != b || mn != n {
                    candle_core::bail!(
                        "cached mask shape ({mb}, {mn}) does not match input ({b}, {n})"
                    );
                }
                m.clone()
            }
            None => Tensor::ones((b, n), DType::U8, device)?,
        };
        let combined = match &self.mask {
            Some(prev) => Tensor::cat(&[prev, &step_mask], 1)?,
            None => {
                if prev_len > 0 {
                    let ones = Tensor::ones((b, prev_len), DType::U8, device)?;
                    Tensor::cat(&[&ones, &step_mask], 1)?
                } else {
                    step_mask
                }
            }
        };
        debug_assert_eq!(combined.dim(1)?, total);
        self.mask = Some(combined.clone());
        Ok(Some(combined))
    }
}

/// Bounded-memory sliding-window KV cache, with optional StreamingLLM attention-sink tokens
/// pinned at the start of the sequence.
#[derive(Debug, Clone)]
pub struct SlidingWindowCache {
    window_size: usize,
    sink_tokens: usize,
    total_seen: usize,
    k: Option<Tensor>,
    v: Option<Tensor>,
}

impl SlidingWindowCache {
    /// Create a sliding-window cache retaining the most recent `window_size` tokens.
    pub fn new(window_size: usize) -> Result<Self> {
        Self::with_sinks(window_size, 0)
    }

    /// Create a sliding-window cache that permanently pins the first `sink_tokens` tokens
    /// (StreamingLLM) plus the most recent `window_size` tokens.
    pub fn with_sinks(window_size: usize, sink_tokens: usize) -> Result<Self> {
        if window_size == 0 {
            candle_core::bail!("SlidingWindowCache window_size must be > 0");
        }
        Ok(Self {
            window_size,
            sink_tokens,
            total_seen: 0,
            k: None,
            v: None,
        })
    }

    /// Total number of tokens processed so far (use as the RoPE position offset).
    pub fn total_seen(&self) -> usize {
        self.total_seen
    }

    /// Number of tokens currently stored in the cache (`<= sink_tokens + window_size`).
    pub fn cached_len(&self) -> usize {
        self.k.as_ref().and_then(|t| t.dim(2).ok()).unwrap_or(0)
    }

    pub fn window_size(&self) -> usize {
        self.window_size
    }

    pub fn sink_tokens(&self) -> usize {
        self.sink_tokens
    }

    pub fn reset(&mut self) {
        self.total_seen = 0;
        self.k = None;
        self.v = None;
    }

    /// Append a new `(b, kv_heads, n, d)` chunk.
    ///
    /// Returns `(k_ctx, v_ctx)` containing the previously cached tokens concatenated with the new
    /// chunk (for attending to during this step), and trims the internal cache to at most
    /// `sink_tokens + window_size` tokens for subsequent steps.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (_, _, n, _) = k.dims4()?;
        let (k_all, v_all) = match (&self.k, &self.v) {
            (Some(pk), Some(pv)) => (Tensor::cat(&[pk, k], 2)?, Tensor::cat(&[pv, v], 2)?),
            _ => (k.clone(), v.clone()),
        };
        let total = k_all.dim(2)?;
        let max_keep = self.sink_tokens + self.window_size;
        let (k_next, v_next) = if total > max_keep {
            if self.sink_tokens > 0 {
                let k_sinks = k_all.narrow(2, 0, self.sink_tokens)?;
                let v_sinks = v_all.narrow(2, 0, self.sink_tokens)?;
                let tail_start = total - self.window_size;
                let k_tail = k_all.narrow(2, tail_start, self.window_size)?;
                let v_tail = v_all.narrow(2, tail_start, self.window_size)?;
                (
                    Tensor::cat(&[&k_sinks, &k_tail], 2)?,
                    Tensor::cat(&[&v_sinks, &v_tail], 2)?,
                )
            } else {
                let tail_start = total - self.window_size;
                (
                    k_all
                        .narrow(2, tail_start, self.window_size)?
                        .contiguous()?,
                    v_all
                        .narrow(2, tail_start, self.window_size)?
                        .contiguous()?,
                )
            }
        } else {
            (k_all.clone(), v_all.clone())
        };
        self.k = Some(k_next);
        self.v = Some(v_next);
        self.total_seen += n;
        Ok((k_all, v_all))
    }
}

/// Compressed latent KV cache for Multi-Latent Attention (DeepSeek-V2/V3 style).
///
/// Stores only the low-rank `c_kv` latent of shape `(b, len, dim_latent_kv)` — plus optional
/// decoupled rotated key subheads `k_rope` of shape `(b, rope_subheads, len, dim_head)` — instead
/// of full-size `(k, v)` head tensors.
#[derive(Debug, Clone)]
pub struct MlaCache {
    max_seq_len: usize,
    dynamic: bool,
    seq_len: usize,
    latent_kv: Option<Tensor>,
    rope_k: Option<Tensor>,
    mask: Option<Tensor>,
}

impl MlaCache {
    /// Create a compressed MLA cache (`max_seq_len == 0` grows dynamically).
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            dynamic: max_seq_len == 0,
            seq_len: 0,
            latent_kv: None,
            rope_k: None,
            mask: None,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Rewind the cursor to `0` while keeping pre-allocated latent buffers.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.mask = None;
    }

    /// Drop buffers and reset the cursor to `0`.
    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.latent_kv = None;
        self.rope_k = None;
        self.mask = None;
        if self.dynamic {
            self.max_seq_len = 0;
        }
    }

    /// Append `latent_kv: (b, n, dim_latent_kv)` and optional `rope_k: (b, rope_subheads, n, d)`.
    /// Returns views over all cached tokens `0..prev_len + n`.
    pub fn append(
        &mut self,
        latent_kv: &Tensor,
        rope_k: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, n, d_lat) = latent_kv.dims3()?;
        let new_len = self.seq_len + n;
        if !self.dynamic && new_len > self.max_seq_len {
            candle_core::bail!(
                "MlaCache overflow: need {new_len} tokens, capacity is {}",
                self.max_seq_len
            );
        }
        let target_cap = if self.dynamic {
            new_len.next_power_of_two().max(64)
        } else {
            self.max_seq_len
        };
        let needs_alloc = match &self.latent_kv {
            None => true,
            Some(buf) => buf.dim(1)? < new_len,
        };
        if needs_alloc {
            let new_lat = Tensor::zeros(
                (b, target_cap, d_lat),
                latent_kv.dtype(),
                latent_kv.device(),
            )?;
            if self.seq_len > 0
                && let Some(old_lat) = &self.latent_kv
            {
                new_lat.slice_set(&old_lat.narrow(1, 0, self.seq_len)?.contiguous()?, 1, 0)?;
            }
            self.latent_kv = Some(new_lat);

            if let Some(rk) = rope_k {
                let (_, rh, _, rd) = rk.dims4()?;
                let new_rk = Tensor::zeros((b, rh, target_cap, rd), rk.dtype(), rk.device())?;
                if self.seq_len > 0
                    && let Some(old_rk) = &self.rope_k
                {
                    new_rk.slice_set(&old_rk.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
                }
                self.rope_k = Some(new_rk);
            }
            if self.dynamic {
                self.max_seq_len = target_cap;
            }
        }
        let lat_buf = self
            .latent_kv
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("MlaCache latent buffer not initialized"))?;
        if n > 0 {
            let src = if latent_kv.is_contiguous() {
                latent_kv.clone()
            } else {
                latent_kv.contiguous()?
            };
            lat_buf.slice_set(&src, 1, self.seq_len)?;
            if let Some(rk) = rope_k {
                let rk_buf = self.rope_k.as_ref().ok_or_else(|| {
                    candle_core::Error::msg("MlaCache rope_k buffer not initialized")
                })?;
                let rk_src = if rk.is_contiguous() {
                    rk.clone()
                } else {
                    rk.contiguous()?
                };
                rk_buf.slice_set(&rk_src, 2, self.seq_len)?;
            }
        }
        self.seq_len = new_len;
        let lat_view = lat_buf.narrow(1, 0, new_len)?;
        let rk_view = self
            .rope_k
            .as_ref()
            .map(|buf| buf.narrow(2, 0, new_len))
            .transpose()?;
        Ok((lat_view, rk_view))
    }

    pub(crate) fn append_mask_for_step(
        &mut self,
        b: usize,
        prev_len: usize,
        n: usize,
        mask: Option<&Tensor>,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        if self.mask.is_none() && mask.is_none() {
            return Ok(None);
        }
        let step_mask = match mask {
            Some(m) => {
                let (mb, mn) = m.dims2()?;
                if mb != b || mn != n {
                    candle_core::bail!(
                        "MlaCache mask shape ({mb}, {mn}) does not match input ({b}, {n})"
                    );
                }
                m.clone()
            }
            None => Tensor::ones((b, n), DType::U8, device)?,
        };
        let combined = match &self.mask {
            Some(prev) => Tensor::cat(&[prev, &step_mask], 1)?,
            None => {
                if prev_len > 0 {
                    let ones = Tensor::ones((b, prev_len), DType::U8, device)?;
                    Tensor::cat(&[&ones, &step_mask], 1)?
                } else {
                    step_mask
                }
            }
        };
        self.mask = Some(combined.clone());
        Ok(Some(combined))
    }
}

/// Constant-memory recurrent state for causal linear-time attention layers
/// (`LinearAttention`, `PerformerAttention`, `TaylorSeriesLinearAttn`).
///
/// Holds the running key-value outer-product accumulator `kv_state: (b, h, d_feat, d_val)` and
/// denominator normalizer `k_sum: (b, h, d_feat)` (accumulated in `F32` for `F16`/`BF16` inputs).
#[derive(Debug, Clone, Default)]
pub struct RecurrentCache {
    pub(crate) kv_state: Option<Tensor>,
    pub(crate) k_sum: Option<Tensor>,
    seq_len: usize,
}

impl RecurrentCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of tokens absorbed into the recurrent state so far.
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Running `Σ φ(k_t)ᵀ v_t` state tensor, if initialized.
    pub fn kv_state(&self) -> Option<&Tensor> {
        self.kv_state.as_ref()
    }

    /// Running `Σ φ(k_t)` normalizer tensor, if initialized.
    pub fn k_sum(&self) -> Option<&Tensor> {
        self.k_sum.as_ref()
    }

    pub fn reset(&mut self) {
        self.kv_state = None;
        self.k_sum = None;
        self.seq_len = 0;
    }

    pub(crate) fn update(&mut self, kv_state: Tensor, k_sum: Tensor, added: usize) {
        self.kv_state = Some(kv_state);
        self.k_sum = Some(k_sum);
        self.seq_len += added;
    }

    /// Run one causal linear-attention prefill or decode step over feature-mapped `q`, `k`
    /// `(b, h, n, fd)` and `v` `(b, h, n, e)`, advancing the `O(fd · e)` recurrent state in place.
    ///
    /// When `n == 1` (autoregressive decode), updates state directly without building a 5D
    /// prefix-sum tensor. For `F16`/`BF16`, accumulates state in `F32` and casts the output back.
    /// If `eps_in_ksum` is true (Performer), computes `q · (k_sum + eps)`; otherwise clamps
    /// `max(q · k_sum, eps)` (Linear / Taylor).
    pub(crate) fn step(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        eps: f64,
        eps_in_ksum: bool,
    ) -> Result<Tensor> {
        let orig_dtype = q.dtype();
        let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
        let (q, k, v) = if upcast {
            (
                q.to_dtype(DType::F32)?,
                k.to_dtype(DType::F32)?,
                v.to_dtype(DType::F32)?,
            )
        } else {
            (q.clone(), k.clone(), v.clone())
        };
        let (b, h, n, _fd) = q.dims4()?;
        let e = v.dim(3)?;
        if n == 0 {
            return Tensor::zeros((b, h, 0, e), orig_dtype, q.device());
        }

        let out = if n == 1 {
            // Fast O(fd * e) decode step: no 5D allocation, no cumsum.
            let q1 = q.squeeze(2)?; // (b, h, fd)
            let k1 = k.squeeze(2)?; // (b, h, fd)
            let v1 = v.squeeze(2)?; // (b, h, e)
            let kv_inc = k1.unsqueeze(D::Minus1)?.broadcast_mul(&v1.unsqueeze(2)?)?; // (b, h, fd, e)
            let kv_state = match &self.kv_state {
                Some(prev) => (prev + kv_inc)?,
                None => kv_inc,
            };
            let k_sum = match &self.k_sum {
                Some(prev) => (prev + k1)?,
                None => k1,
            };
            let num = mm(&q1.unsqueeze(2)?, &kv_state)?; // (b, h, 1, e)
            let den = if eps_in_ksum {
                q1.mul(&(&k_sum + eps)?)?
                    .sum_keepdim(D::Minus1)?
                    .unsqueeze(2)?
            } else {
                q1.mul(&k_sum)?
                    .sum_keepdim(D::Minus1)?
                    .maximum(eps)?
                    .unsqueeze(2)?
            };
            self.update(kv_state, k_sum, 1);
            num.broadcast_div(&den)?
        } else {
            let (out, final_kv, final_k) = chunkwise_causal_linear_with_state(
                &q,
                &k,
                &v,
                self.kv_state.as_ref(),
                self.k_sum.as_ref(),
                DEFAULT_LINEAR_CHUNK_SIZE,
                eps,
                eps_in_ksum,
            )?;
            self.update(final_kv, final_k, n);
            out
        };
        if upcast {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }
}

/// Pre-allocated symmetric per-token, per-head INT8 KV cache (stored as offset-127 `U8` payloads
/// with `F32` scales).
///
/// Reduces KV cache memory by ~4× vs `F32` (~2× vs `F16`/`BF16`) while keeping per-token decode
/// error small. Quantization formula per `(b, kv_head, pos)` vector:
///
/// * `scale = max(|x|) / 127.0` (clamped to `>= 1e-8`)
/// * `q = round(x / scale).clamp(-127, 127) + 127` stored as `DType::U8`
/// * `dequant(q, scale) = (q - 127) * scale`
#[derive(Debug, Clone)]
pub struct QuantizedKvCache {
    max_seq_len: usize,
    dynamic: bool,
    seq_len: usize,
    k_q: Option<Tensor>,     // (b, kv_heads, cap, d) U8
    v_q: Option<Tensor>,     // (b, kv_heads, cap, d) U8
    k_scale: Option<Tensor>, // (b, kv_heads, cap, 1) F32
    v_scale: Option<Tensor>, // (b, kv_heads, cap, 1) F32
    mask: Option<Tensor>,
}

impl QuantizedKvCache {
    /// Create a quantized KV cache pre-allocated for `max_seq_len` tokens (`0` = dynamic growth).
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            dynamic: max_seq_len == 0,
            seq_len: 0,
            k_q: None,
            v_q: None,
            k_scale: None,
            v_scale: None,
            mask: None,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.mask = None;
    }

    pub fn clear(&mut self) {
        self.seq_len = 0;
        self.k_q = None;
        self.v_q = None;
        self.k_scale = None;
        self.v_scale = None;
        self.mask = None;
        if self.dynamic {
            self.max_seq_len = 0;
        }
    }

    /// Quantize `(b, h, n, d)` float tensor to `(u8_payload, f32_scale)`.
    fn quantize(t: &Tensor) -> Result<(Tensor, Tensor)> {
        let tf = t.to_dtype(DType::F32)?;
        let scale = (tf.abs()?.max_keepdim(D::Minus1)? / 127.0)?.maximum(1e-8)?;
        let q = (tf.broadcast_div(&scale)?.round()?.clamp(-127.0, 127.0)? + 127.0)?
            .to_dtype(DType::U8)?;
        Ok((q, scale))
    }

    fn dequantize(q: &Tensor, scale: &Tensor, out_dtype: DType) -> Result<Tensor> {
        let f = (q.to_dtype(DType::F32)? - 127.0)?.broadcast_mul(scale)?;
        if out_dtype == DType::F32 {
            Ok(f)
        } else {
            f.to_dtype(out_dtype)
        }
    }

    fn ensure_capacity(
        &mut self,
        b: usize,
        kv_heads: usize,
        d: usize,
        need: usize,
        device: &Device,
    ) -> Result<()> {
        if !self.dynamic && need > self.max_seq_len {
            candle_core::bail!(
                "QuantizedKvCache overflow: need {need} tokens, capacity is {}",
                self.max_seq_len
            );
        }
        let target_cap = if self.dynamic {
            need.next_power_of_two().max(64)
        } else {
            self.max_seq_len
        };
        let needs_alloc = match &self.k_q {
            None => true,
            Some(buf) => {
                let (eb, eh, ecap, ed) = buf.dims4()?;
                if eb != b || eh != kv_heads || ed != d {
                    candle_core::bail!(
                        "QuantizedKvCache shape mismatch: cache ({eb}, {eh}, _, {ed}) vs ({b}, {kv_heads}, _, {d})"
                    );
                }
                ecap < need
            }
        };
        if needs_alloc {
            let new_kq = Tensor::zeros((b, kv_heads, target_cap, d), DType::U8, device)?;
            let new_vq = Tensor::zeros((b, kv_heads, target_cap, d), DType::U8, device)?;
            let new_ks = Tensor::ones((b, kv_heads, target_cap, 1), DType::F32, device)?;
            let new_vs = Tensor::ones((b, kv_heads, target_cap, 1), DType::F32, device)?;
            if self.seq_len > 0
                && let (Some(okq), Some(ovq), Some(oks), Some(ovs)) =
                    (&self.k_q, &self.v_q, &self.k_scale, &self.v_scale)
            {
                new_kq.slice_set(&okq.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
                new_vq.slice_set(&ovq.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
                new_ks.slice_set(&oks.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
                new_vs.slice_set(&ovs.narrow(2, 0, self.seq_len)?.contiguous()?, 2, 0)?;
            }
            self.k_q = Some(new_kq);
            self.v_q = Some(new_vq);
            self.k_scale = Some(new_ks);
            self.v_scale = Some(new_vs);
            if self.dynamic {
                self.max_seq_len = target_cap;
            }
        }
        Ok(())
    }

    /// Quantize and append `(k, v)` of shape `(b, kv_heads, n, d)`, returning dequantized
    /// `(k_all, v_all)` in `k.dtype()` over `0..prev_len + n`.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, kv_heads, n, d) = k.dims4()?;
        let (vb, vh, vn, vd) = v.dims4()?;
        if (b, kv_heads, n, d) != (vb, vh, vn, vd) {
            candle_core::bail!("QuantizedKvCache::append shape mismatch: k={k:?}, v={v:?}");
        }
        let out_dtype = k.dtype();
        let new_len = self.seq_len + n;
        self.ensure_capacity(b, kv_heads, d, new_len, k.device())?;
        let (kq, ks) = Self::quantize(k)?;
        let (vq, vs) = Self::quantize(v)?;
        let (Some(kq_buf), Some(vq_buf), Some(ks_buf), Some(vs_buf)) =
            (&self.k_q, &self.v_q, &self.k_scale, &self.v_scale)
        else {
            candle_core::bail!("QuantizedKvCache buffers not initialized");
        };
        if n > 0 {
            kq_buf.slice_set(&kq.contiguous()?, 2, self.seq_len)?;
            vq_buf.slice_set(&vq.contiguous()?, 2, self.seq_len)?;
            ks_buf.slice_set(&ks.contiguous()?, 2, self.seq_len)?;
            vs_buf.slice_set(&vs.contiguous()?, 2, self.seq_len)?;
        }
        self.seq_len = new_len;
        let k_all = Self::dequantize(
            &kq_buf.narrow(2, 0, new_len)?,
            &ks_buf.narrow(2, 0, new_len)?,
            out_dtype,
        )?;
        let v_all = Self::dequantize(
            &vq_buf.narrow(2, 0, new_len)?,
            &vs_buf.narrow(2, 0, new_len)?,
            out_dtype,
        )?;
        Ok((k_all, v_all))
    }

    pub(crate) fn append_mask_for_step(
        &mut self,
        b: usize,
        prev_len: usize,
        n: usize,
        mask: Option<&Tensor>,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        if self.mask.is_none() && mask.is_none() {
            return Ok(None);
        }
        let step_mask = match mask {
            Some(m) => m.clone(),
            None => Tensor::ones((b, n), DType::U8, device)?,
        };
        let combined = match &self.mask {
            Some(prev) => Tensor::cat(&[prev, &step_mask], 1)?,
            None => {
                if prev_len > 0 {
                    let ones = Tensor::ones((b, prev_len), DType::U8, device)?;
                    Tensor::cat(&[&ones, &step_mask], 1)?
                } else {
                    step_mask
                }
            }
        };
        self.mask = Some(combined.clone());
        Ok(Some(combined))
    }
}
