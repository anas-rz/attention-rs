//! Local (windowed) attention following lucidrains' `local-attention`: the sequence is split into
//! windows of `window_size`; each window attends to itself plus `look_backward` previous and
//! `look_forward` following windows. Cost is O(n · window_size).

use candle_core::{D, Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};

use crate::SelfAttention;
use crate::cache::{CachedAttention, SlidingWindowCache};
use crate::positional::RotaryEmbedding;
use crate::utils::{
    MASK_VALUE, masked_fill, merge_heads, pad_to_multiple, scaled_dot_product_attention,
    softmax_last_dim_f32, split_heads,
};

#[derive(Debug, Clone, Copy)]
pub struct LocalAttentionConfig {
    pub window_size: usize,
    pub causal: bool,
    pub look_backward: usize,
    /// lucidrains default: `0` if causal else `1`.
    pub look_forward: usize,
    /// Restrict each query to exactly `window_size * look_backward` keys behind it (and
    /// `window_size * look_forward` ahead), instead of whole neighbouring windows.
    /// `LocalAttention` defaults to `false`; `LocalMHA` defaults to `true`.
    pub exact_windowsize: bool,
}

impl LocalAttentionConfig {
    pub fn new(window_size: usize, causal: bool) -> Self {
        Self {
            window_size,
            causal,
            look_backward: 1,
            look_forward: usize::from(!causal),
            exact_windowsize: false,
        }
    }

    pub fn exact_windowsize(mut self, exact: bool) -> Self {
        self.exact_windowsize = exact;
        self
    }

    pub fn look_backward(mut self, n: usize) -> Self {
        self.look_backward = n;
        self
    }

    pub fn look_forward(mut self, n: usize) -> Self {
        self.look_forward = n;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.window_size == 0 {
            candle_core::bail!("window_size must be > 0");
        }
        if self.causal && self.look_forward > 0 {
            candle_core::bail!("cannot look forward if causal");
        }
        Ok(())
    }
}

/// Concatenate each window with its neighbours along the token axis.
/// `x`: `(B, W, w, d)` → `(B, W, w * (back + fwd + 1), d)` (out-of-range windows are zeros).
fn look_around(x: &Tensor, back: usize, fwd: usize) -> Result<Tensor> {
    let windows = x.dim(1)?;
    let padded = x.pad_with_zeros(1, back, fwd)?;
    let parts: Vec<Tensor> = (0..=back + fwd)
        .map(|o| padded.narrow(1, o, windows))
        .collect::<Result<_>>()?;
    Tensor::cat(&parts, 2)
}

/// `(W, w, w*L)` u8 "is masked" condition for invalid (padding / out of range / future) keys.
fn window_mask(
    n: usize,
    windows: usize,
    cfg: &LocalAttentionConfig,
    device: &Device,
) -> Result<Tensor> {
    let w = cfg.window_size;
    let span = cfg.look_backward + cfg.look_forward + 1;
    let mut data = Vec::with_capacity(windows * w * w * span);
    for win in 0..windows {
        for t in 0..w {
            let q_pos = win * w + t;
            for o in 0..span {
                for s in 0..w {
                    let k_win = win as isize - cfg.look_backward as isize + o as isize;
                    let k_pos = k_win * w as isize + s as isize;
                    // Deviation from local-attention: keys in the autopadded tail (>= n) are always
                    // masked; lucidrains only masks them when a key mask is passed.
                    let invalid = k_win < 0 || k_win >= windows as isize || k_pos as usize >= n;
                    let (q, k) = (q_pos as isize, k_pos);
                    let back = (w * cfg.look_backward) as isize;
                    let fwd = (w * cfg.look_forward) as isize;
                    let masked = if cfg.causal {
                        k > q || (cfg.exact_windowsize && q > k + back)
                    } else {
                        cfg.exact_windowsize && (k - fwd > q || q > k + back)
                    };
                    data.push(u8::from(invalid || masked));
                }
            }
        }
    }
    Tensor::from_vec(data, (windows, w, w * span), device)
}

/// Windowed attention. `q`,`k`,`v`: `(b, h, n, d)`; `mask`: optional `(b, n)` keep-mask.
///
/// `rotary`, if given, is applied per window as in local-attention: keys in a look-around span get
/// positions `0..span * w`, and queries take the last `w` of those positions.
pub fn local_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    cfg: &LocalAttentionConfig,
    rotary: Option<&RotaryEmbedding>,
) -> Result<Tensor> {
    cfg.validate()?;
    let (b, h, n, d) = q.dims4()?;
    let w = cfg.window_size;
    let span = cfg.look_backward + cfg.look_forward + 1;
    let scale = (d as f64).powf(-0.5);

    let (q, _) = pad_to_multiple(q, 2, w)?;
    let (k, _) = pad_to_multiple(k, 2, w)?;
    let (v, _) = pad_to_multiple(v, 2, w)?;
    let padded = q.dim(2)?;
    let windows = padded / w;
    let bh = b * h;

    let bq = (q.reshape((bh, windows, w, d))? * scale)?;
    let bk = look_around(
        &k.reshape((bh, windows, w, d))?,
        cfg.look_backward,
        cfg.look_forward,
    )?;
    let bv = look_around(
        &v.reshape((bh, windows, w, d))?,
        cfg.look_backward,
        cfg.look_forward,
    )?;
    let (bq, bk) = match rotary {
        Some(rot) => (rot.rotate(&bq, (span - 1) * w)?, rot.rotate(&bk, 0)?),
        None => (bq, bk),
    };

    let flat = |t: &Tensor, len: usize| t.contiguous()?.reshape((bh * windows, len, d));
    let sim = flat(&bq, w)?
        .matmul(&flat(&bk, w * span)?.t()?.contiguous()?)?
        .reshape((b, h, windows, w, w * span))?;

    let mut sim = masked_fill(&sim, &window_mask(n, windows, cfg, q.device())?, MASK_VALUE)?;

    if let Some(mask) = mask {
        let (m, _) = pad_to_multiple(mask, 1, w)?;
        let m = look_around(
            &m.reshape((b, windows, w, 1))?,
            cfg.look_backward,
            cfg.look_forward,
        )?
        .reshape((b, 1, windows, 1, w * span))?;
        sim = masked_fill(&sim, &m.eq(0u8)?, MASK_VALUE)?;
    }

    let attn = softmax_last_dim_f32(&sim)?;
    let out = attn
        .reshape((bh * windows, w, w * span))?
        .matmul(&flat(&bv, w * span)?)?
        .reshape((b, h, padded, d))?;
    out.narrow(D::Minus2, 0, n)
}

/// Multi-head local attention block (lucidrains' `LocalMHA`, minus prenorm / qk-rmsnorm / value gates).
///
/// To match `LocalMHA` defaults, use `LocalAttentionConfig::new(w, causal).exact_windowsize(true)`
/// with `use_rotary = true`.
#[derive(Debug, Clone)]
pub struct LocalMHA {
    heads: usize,
    cfg: LocalAttentionConfig,
    to_qkv: Linear,
    to_out: Linear,
    rotary: Option<RotaryEmbedding>,
}

impl LocalMHA {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        cfg: LocalAttentionConfig,
        use_rotary: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        cfg.validate()?;
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            cfg,
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            to_out: linear_no_bias(inner, dim, vb.pp("to_out"))?,
            rotary: use_rotary
                .then(|| RotaryEmbedding::new(dim_head, 10_000.0, vb.device()))
                .transpose()?,
        })
    }
}

impl SelfAttention for LocalMHA {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let q = split_heads(&qkv[0], self.heads)?;
        let k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;
        let out = local_attention(&q, &k, &v, mask, &self.cfg, self.rotary.as_ref())?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}

impl CachedAttention for LocalMHA {
    type Cache = SlidingWindowCache;

    /// `max_seq_len` overrides the sliding window capacity when `> 0`; `0` uses the layer's
    /// `window_size * look_backward`.
    fn new_cache(&self, max_seq_len: usize) -> Result<Self::Cache> {
        let win = if max_seq_len > 0 {
            max_seq_len
        } else {
            self.cfg.window_size * self.cfg.look_backward.max(1)
        };
        SlidingWindowCache::new(win)
    }

    /// Incremental causal sliding-window decoding.
    ///
    /// When `use_rotary` is enabled, rotary positions use global sequence offsets (`cache.total_seen()`)
    /// as in Mistral/Gemma sliding-window serving (unlike [`local_attention`]'s per-window local
    /// positions). Without rotary, exact causal single-token decoding matches exact-window local
    /// attention over the `window_size` past keys.
    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        if !self.cfg.causal {
            candle_core::bail!("CachedAttention for LocalMHA requires causal = true");
        }
        if mask.is_some() {
            candle_core::bail!("key padding masks are not supported for cached LocalMHA");
        }
        let pos = cache.total_seen();
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let mut q = split_heads(&qkv[0], self.heads)?;
        let mut k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;
        if let Some(rot) = &self.rotary {
            q = rot.rotate(&q, pos)?;
            k = rot.rotate(&k, pos)?;
        }
        let (k, v) = cache.append(&k, &v)?;
        let (i, j) = (q.dim(2)?, k.dim(2)?);
        let max_back = cache.window_size();
        // Enforce exact causal + sliding-window distance when processing a multi-token chunk
        // longer than 1 token (for single-token decode the cache is already <= window_size).
        let out = if i == 1 && j <= max_back + cache.sink_tokens() + 1 {
            scaled_dot_product_attention(&q, &k, &v, None, true, None, None)?
        } else {
            let offset = j.saturating_sub(i);
            let mut blocked = Vec::with_capacity(i * j);
            let sinks = cache.sink_tokens();
            for r in 0..i {
                let q_idx = r + offset;
                for c in 0..j {
                    let is_future = c > q_idx;
                    let is_sink = c < sinks;
                    let too_far = !is_sink && q_idx.saturating_sub(c) > max_back;
                    blocked.push(u8::from(is_future || too_far));
                }
            }
            let cond = Tensor::from_vec(blocked, (1, 1, i, j), q.device())?;
            let d = q.dim(D::Minus1)?;
            let scale = (d as f64).powf(-0.5);
            let sim = masked_fill(
                &(crate::utils::mm(&q, &k.t()?)? * scale)?,
                &cond,
                MASK_VALUE,
            )?;
            let attn = softmax_last_dim_f32(&sim)?;
            crate::utils::mm(&attn, &v)?
        };
        self.to_out.forward(&merge_heads(&out)?)
    }
}
