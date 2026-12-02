//! Attention execution backend selection, hardware kernel dispatch (CUDA FlashAttention-2,
//! Apple Metal fused SDPA), and split-K FlashDecoding.

use candle_core::{D, DType, Device, Result, Tensor};

use crate::memory_efficient::memory_efficient_attention;
use crate::mha::AttendOptions;
use crate::utils::{
    KvRepeatLayout, MASK_VALUE, causal_mask, masked_fill, mm, repeat_kv_with_layout,
};

/// Execution kernel selected for scaled dot-product attention ([`crate::mha::attend`] and
/// [`crate::mha::Attention`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttentionBackend {
    /// Automatically choose the fastest exact kernel supported by the active device, dtype,
    /// head geometry, and attention options.
    #[default]
    Auto,
    /// Standard eager Candle tensor ops (exact reference path).
    Eager,
    /// CUDA FlashAttention-2 via `candle-flash-attn` (requires the `flash-attn` Cargo feature,
    /// CUDA device, and `F16`/`BF16` tensors).
    FlashAttn,
    /// Apple Metal fused SDPA / 2-pass FlashDecoding via `candle_nn::ops::sdpa` (requires the
    /// `metal` Cargo feature and a Metal device).
    MetalSdpa,
    /// Split-K FlashDecoding across the key/value sequence with exact online-softmax reduction.
    /// `num_splits == 0` chooses a split count automatically.
    FlashDecoding { num_splits: usize },
    /// Tiled online-softmax attention (Rabe & Staats) with bounded `O(q_bucket * k_bucket)` memory.
    Chunked { q_bucket: usize, k_bucket: usize },
}

/// Concrete kernel that [`AttentionBackend::Auto`] will execute for the given tensors & options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedBackend {
    Eager,
    FlashAttn,
    MetalSdpa,
    FlashDecoding { num_splits: usize },
    Chunked { q_bucket: usize, k_bucket: usize },
}

fn has_exotic_options(opts: &AttendOptions) -> bool {
    opts.add_zero_kv
        || opts.pre_talking_heads.is_some()
        || opts.post_talking_heads.is_some()
        || opts.sparse_topk.is_some()
        || opts.sink_logits.is_some()
        || (opts.train && opts.dropout > 0.0)
}

fn metal_sdpa_supported(
    q: &Tensor,
    k: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
) -> Result<bool> {
    if !matches!(q.device(), Device::Metal(_)) {
        return Ok(false);
    }
    if !cfg!(feature = "metal") {
        return Ok(false);
    }
    if q.track_op() || k.track_op() {
        // candle_nn::ops::sdpa uses apply_op3_no_bwd; stay differentiable during training.
        return Ok(false);
    }
    if has_exotic_options(opts) || mask.is_some() || bias.is_some() {
        return Ok(false);
    }
    let (_, heads, q_seq, d) = q.dims4()?;
    let (_, kv_heads, k_seq, kd) = k.dims4()?;
    if d != kd || !heads.is_multiple_of(kv_heads) {
        return Ok(false);
    }
    if heads != kv_heads && opts.kv_repeat_layout != KvRepeatLayout::Contiguous {
        return Ok(false);
    }
    let supported_dim = matches!(d, 32 | 64 | 72 | 80 | 96 | 128 | 256 | 512);
    if !supported_dim {
        return Ok(false);
    }
    if !matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32) {
        return Ok(false);
    }
    if q_seq == 1 {
        Ok(q_seq <= k_seq)
    } else {
        // Metal full SDPA requires softcapping disabled and does not support (d=512, F32).
        Ok(opts.logit_softclamp.is_none() && !(d == 512 && q.dtype() == DType::F32))
    }
}

fn flash_attn_supported(
    q: &Tensor,
    k: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
) -> Result<bool> {
    if !matches!(q.device(), Device::Cuda(_)) {
        return Ok(false);
    }
    if !cfg!(feature = "flash-attn") {
        return Ok(false);
    }
    if has_exotic_options(opts)
        || mask.is_some()
        || bias.is_some()
        || opts.logit_softclamp.is_some()
    {
        return Ok(false);
    }
    if !matches!(q.dtype(), DType::F16 | DType::BF16) {
        return Ok(false);
    }
    let (_, heads, _, d) = q.dims4()?;
    let (_, kv_heads, _, kd) = k.dims4()?;
    if d != kd || d == 0 || d > 256 || !d.is_multiple_of(8) || !heads.is_multiple_of(kv_heads) {
        return Ok(false);
    }
    if heads != kv_heads && opts.kv_repeat_layout != KvRepeatLayout::Contiguous {
        return Ok(false);
    }
    Ok(true)
}

fn flash_decoding_supported(opts: &AttendOptions) -> bool {
    !has_exotic_options(opts)
}

/// Inspect which concrete kernel will run for `(q, k, mask, bias, opts)`.
pub fn resolve_backend(
    q: &Tensor,
    k: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
) -> Result<ResolvedBackend> {
    match opts.backend {
        AttentionBackend::Eager => Ok(ResolvedBackend::Eager),
        AttentionBackend::FlashAttn => {
            if flash_attn_supported(q, k, mask, bias, opts)? {
                Ok(ResolvedBackend::FlashAttn)
            } else {
                Ok(ResolvedBackend::Eager)
            }
        }
        AttentionBackend::MetalSdpa => {
            if metal_sdpa_supported(q, k, mask, bias, opts)? {
                Ok(ResolvedBackend::MetalSdpa)
            } else {
                Ok(ResolvedBackend::Eager)
            }
        }
        AttentionBackend::FlashDecoding { num_splits } => {
            if flash_decoding_supported(opts) {
                Ok(ResolvedBackend::FlashDecoding { num_splits })
            } else {
                Ok(ResolvedBackend::Eager)
            }
        }
        AttentionBackend::Chunked { q_bucket, k_bucket } => {
            if !has_exotic_options(opts) && bias.is_none() && opts.logit_softclamp.is_none() {
                Ok(ResolvedBackend::Chunked { q_bucket, k_bucket })
            } else {
                Ok(ResolvedBackend::Eager)
            }
        }
        AttentionBackend::Auto => {
            if flash_attn_supported(q, k, mask, bias, opts)? {
                return Ok(ResolvedBackend::FlashAttn);
            }
            if metal_sdpa_supported(q, k, mask, bias, opts)? {
                return Ok(ResolvedBackend::MetalSdpa);
            }
            let (_, _, i, _) = q.dims4()?;
            let j = k.dim(2)?;
            // Auto-enable split-K FlashDecoding for single/few-token autoregressive decode over
            // long contexts where parallelism across the KV dimension pays off.
            if flash_decoding_supported(opts) && i <= 4 && j >= 1024 {
                return Ok(ResolvedBackend::FlashDecoding { num_splits: 0 });
            }
            Ok(ResolvedBackend::Eager)
        }
    }
}

/// Attempt to execute attention via a specialized backend; returns `Ok(None)` when the caller
/// should run the eager reference path.
pub(crate) fn try_dispatch_attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
) -> Result<Option<Tensor>> {
    match resolve_backend(q, k, mask, bias, opts)? {
        ResolvedBackend::Eager => Ok(None),
        ResolvedBackend::FlashAttn => {
            #[cfg(feature = "flash-attn")]
            {
                let d = q.dim(D::Minus1)?;
                let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt()) as f32;
                // candle-flash-attn expects `(b, seq, heads, dim)` contiguous layout.
                let qt = q.transpose(1, 2)?.contiguous()?;
                let kt = k.transpose(1, 2)?.contiguous()?;
                let vt = v.transpose(1, 2)?.contiguous()?;
                let out = candle_flash_attn::flash_attn(&qt, &kt, &vt, scale, opts.causal)?;
                return Ok(Some(out.transpose(1, 2)?.contiguous()?));
            }
            #[cfg(not(feature = "flash-attn"))]
            {
                let _ = (q, k, v);
                Ok(None)
            }
        }
        ResolvedBackend::MetalSdpa => {
            #[cfg(feature = "metal")]
            {
                let d = q.dim(D::Minus1)?;
                let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt()) as f32;
                let softcap = opts.logit_softclamp.unwrap_or(1.0) as f32;
                let out = candle_nn::ops::sdpa(
                    &q.contiguous()?,
                    &k.contiguous()?,
                    &v.contiguous()?,
                    None,
                    opts.causal,
                    scale,
                    softcap,
                )?;
                return Ok(Some(out));
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = (q, k, v);
                Ok(None)
            }
        }
        ResolvedBackend::FlashDecoding { num_splits } => {
            let out = flash_decoding_attention(q, k, v, mask, bias, opts, num_splits)?;
            Ok(Some(out))
        }
        ResolvedBackend::Chunked { q_bucket, k_bucket } => {
            let heads = q.dim(1)?;
            let n_rep = heads / k.dim(1)?;
            let k = repeat_kv_with_layout(k, n_rep, opts.kv_repeat_layout)?;
            let v = repeat_kv_with_layout(v, n_rep, opts.kv_repeat_layout)?;
            let mut out =
                memory_efficient_attention(q, &k, &v, mask, opts.causal, q_bucket, k_bucket)?;
            if let Some(mask) = mask {
                let b = q.dim(0)?;
                let any_kept = mask
                    .max_keepdim(1)?
                    .to_dtype(out.dtype())?
                    .reshape((b, 1, 1, 1))?;
                out = out.broadcast_mul(&any_kept)?;
            }
            Ok(Some(out))
        }
    }
}

/// Split-K FlashDecoding attention (Dao et al., 2023) with exact log-sum-exp reduction.
///
/// Partitions the key/value sequence `0..j` into `num_splits` chunks (`0` chooses automatically
/// based on `j` and available CPU threads), computes each chunk's `(o_s, m_s, l_s)` in parallel
/// on CPU (or chunked on GPU) in `F32` for `F16`/`BF16` stability, and combines them with an
/// exact online-softmax reduction:
///
/// `O = (Σ_s exp(m_s - m_global) * o_s) / (Σ_s exp(m_s - m_global) * l_s)`.
pub fn flash_decoding_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    bias: Option<&Tensor>,
    opts: &AttendOptions,
    num_splits: usize,
) -> Result<Tensor> {
    let (b, heads, i, d) = q.dims4()?;
    let (kb, kv_heads, j, kd) = k.dims4()?;
    if kb != b || kd != d || !heads.is_multiple_of(kv_heads) {
        candle_core::bail!("flash_decoding_attention shape mismatch: q={q:?}, k={k:?}");
    }
    if i == 0 || j == 0 {
        return Tensor::zeros((b, heads, i, v.dim(3)?), q.dtype(), q.device());
    }

    let orig_dtype = q.dtype();
    let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
    let n_rep = heads / kv_heads;
    let k = repeat_kv_with_layout(k, n_rep, opts.kv_repeat_layout)?;
    let v = repeat_kv_with_layout(v, n_rep, opts.kv_repeat_layout)?;
    let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt());
    let q_scaled = (q * scale)?;
    let offset = j.saturating_sub(i);

    let auto_splits = if num_splits > 0 {
        num_splits
    } else {
        let threads = candle_core::utils::get_num_threads().max(1);
        (j / 128).clamp(1, threads.clamp(2, 16))
    };
    let splits = auto_splits.min(j).max(1);
    let chunk_len = j.div_ceil(splits);

    // Pre-build slice bounds skipping entirely future splits under causal masking.
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(splits);
    for s in 0..splits {
        let start = s * chunk_len;
        if start >= j {
            break;
        }
        let len = chunk_len.min(j - start);
        if opts.causal && start > i - 1 + offset {
            break;
        }
        ranges.push((start, len));
    }

    let full_causal = if opts.causal {
        Some(causal_mask(i, j, q.device())?)
    } else {
        None
    };

    let compute_split = |start: usize, len: usize| -> Result<(Tensor, Tensor, Tensor)> {
        let ks = k.narrow(2, start, len)?;
        let vs = v.narrow(2, start, len)?;
        let mut sim = mm(&q_scaled, &ks.t()?)?;
        if upcast {
            sim = sim.to_dtype(DType::F32)?;
        }
        if let Some(bias) = bias {
            let b_slice = bias.narrow(D::Minus1, start, len)?;
            let b_slice = if b_slice.dtype() == sim.dtype() {
                b_slice
            } else {
                b_slice.to_dtype(sim.dtype())?
            };
            sim = sim.broadcast_add(&b_slice)?;
        }
        if let Some(cap) = opts.logit_softclamp {
            sim = ((sim / cap)?.tanh()? * cap)?;
        }
        if let Some(mask) = mask {
            let m = mask
                .narrow(1, start, len)?
                .eq(0u8)?
                .reshape((b, 1, 1, len))?;
            sim = masked_fill(&sim, &m, MASK_VALUE)?;
        }
        if let Some(cm) = &full_causal {
            let cm_s = cm.narrow(1, start, len)?;
            sim = masked_fill(&sim, &cm_s, MASK_VALUE)?;
        }
        let m_s = sim.max_keepdim(D::Minus1)?; // (b, h, i, 1)
        let exp_s = sim.broadcast_sub(&m_s)?.exp()?;
        let l_s = exp_s.sum_keepdim(D::Minus1)?; // (b, h, i, 1)
        let vs_acc = if upcast { vs.to_dtype(DType::F32)? } else { vs };
        let o_s = mm(&exp_s, &vs_acc)?; // (b, h, i, d_v)
        Ok((o_s, m_s, l_s))
    };

    // On CPU with multiple splits, execute split-K chunks concurrently across OS threads.
    let partials: Vec<(Tensor, Tensor, Tensor)> =
        if matches!(q.device(), Device::Cpu) && ranges.len() > 1 {
            std::thread::scope(|scope| {
                let handles: Vec<_> = ranges
                    .iter()
                    .map(|&(start, len)| scope.spawn(move || compute_split(start, len)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().map_err(|_| {
                            candle_core::Error::msg("flash_decoding worker thread panicked")
                        })?
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        } else {
            ranges
                .iter()
                .map(|&(start, len)| compute_split(start, len))
                .collect::<Result<Vec<_>>>()?
        };

    // Exact log-sum-exp reduction across splits.
    let mut iter = partials.into_iter();
    let Some((mut acc_o, mut max_m, mut acc_l)) = iter.next() else {
        candle_core::bail!("flash_decoding_attention produced no splits");
    };
    for (o_s, m_s, l_s) in iter {
        let new_m = max_m.maximum(&m_s)?;
        let w_old = (&max_m - &new_m)?.exp()?;
        let w_new = (&m_s - &new_m)?.exp()?;
        acc_o = (acc_o.broadcast_mul(&w_old)? + o_s.broadcast_mul(&w_new)?)?;
        acc_l = (acc_l.broadcast_mul(&w_old)? + l_s.broadcast_mul(&w_new)?)?;
        max_m = new_m;
    }

    let mut out = acc_o.broadcast_div(&acc_l)?;
    if upcast {
        out = out.to_dtype(orig_dtype)?;
    }
    if let Some(mask) = mask {
        let any_kept = mask
            .max_keepdim(1)?
            .to_dtype(out.dtype())?
            .reshape((b, 1, 1, 1))?;
        out = out.broadcast_mul(&any_kept)?;
    }
    Ok(out)
}
