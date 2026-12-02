//! Long-Short Transformer attention (Zhu et al.), following lucidrains' `long-short-transformer`:
//! each query attends to a local window (its own and neighbouring windows) plus `r` global tokens per
//! segment, obtained by a learned dynamic projection of the keys. Keys and values share one projection.
//!
//! Matches the PyTorch module's details: rotary (interleaved, full head dim) on queries *and* the shared
//! key/values, `LayerNorm` on local and global key/values (local windows out of range are padded with
//! `-1` before normalisation), and causal global segments that become visible only once a query is at
//! or past the segment's last position.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias};

use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{
    MASK_VALUE, causal_mask, masked_fill, merge_heads, mm, softmax_f32, softmax_last_dim_f32,
    split_heads,
};

#[derive(Debug, Clone)]
pub struct LongShortAttention {
    heads: usize,
    scale: f64,
    causal: bool,
    window_size: usize,
    segment_size: usize,
    to_dynamic_proj: Linear,
    local_norm: LayerNorm,
    global_norm: LayerNorm,
    rotary: RotaryEmbedding,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl LongShortAttention {
    /// lucidrains defaults: `causal = true`, `window_size = 128`, `segment_size = 16`, `r = 1`.
    /// `segment_size` must divide `window_size` (the PyTorch module fails otherwise when padding).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        causal: bool,
        window_size: usize,
        segment_size: usize,
        r: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if segment_size == 0 || window_size == 0 {
            candle_core::bail!("window_size and segment_size must be > 0");
        }
        if causal && r >= segment_size {
            candle_core::bail!("r ({r}) must be less than segment_size ({segment_size}) if causal");
        }
        if !window_size.is_multiple_of(segment_size) {
            candle_core::bail!(
                "segment_size ({segment_size}) must divide window_size ({window_size})"
            );
        }
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            causal,
            window_size,
            segment_size,
            to_dynamic_proj: linear_no_bias(dim_head, r, vb.pp("to_dynamic_proj"))?,
            local_norm: layer_norm(dim_head, 1e-5, vb.pp("local_norm"))?,
            global_norm: layer_norm(dim_head, 1e-5, vb.pp("global_norm"))?,
            rotary: RotaryEmbedding::with_layout(
                dim_head,
                10_000.0,
                RotaryLayout::Interleaved,
                vb.device(),
            )?,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, inner, vb.pp("to_kv"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
        })
    }

    fn pad_multiple(&self) -> usize {
        let (w, s) = (self.window_size, self.segment_size);
        if self.causal { w / gcd(w, s) * s } else { w }
    }

    /// Concatenate each window with its neighbours, padding missing windows with `value`.
    /// `t`: `(B, W, w, ...)` → `(B, W, w * span, ...)`.
    fn look_around(t: &Tensor, back: usize, fwd: usize, value: f64) -> Result<Tensor> {
        let windows = t.dim(1)?;
        let mut pad_shape = t.dims().to_vec();
        pad_shape[1] = 1;
        let pad = (Tensor::ones(pad_shape, t.dtype(), t.device())? * value)?;
        let mut parts: Vec<Tensor> = std::iter::repeat_n(pad.clone(), back).collect();
        parts.push(t.clone());
        parts.extend(std::iter::repeat_n(pad, fwd));
        let padded = Tensor::cat(&parts, 1)?;
        let views: Vec<Tensor> = (0..=back + fwd)
            .map(|o| padded.narrow(1, o, windows))
            .collect::<Result<_>>()?;
        Tensor::cat(&views, 2)
    }
}

impl crate::SelfAttention for LongShortAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let (h, w, s) = (self.heads, self.window_size, self.segment_size);
        let mult = self.pad_multiple();
        let pad = (mult - n % mult) % mult;
        let x = x.pad_with_zeros(1, 0, pad)?;
        let len = n + pad;
        let windows = len / w;
        let mask = match (mask, pad > 0) {
            (Some(m), true) => Some(m.pad_with_zeros(1, 0, pad)?),
            (None, true) => {
                Some(Tensor::ones((b, n), DType::U8, x.device())?.pad_with_zeros(1, 0, pad)?)
            }
            (m, false) => m.cloned(),
        };

        let q = split_heads(&self.to_q.forward(&x)?, h)?;
        let kv = split_heads(&self.to_kv.forward(&x)?, h)?;
        let q = (self.rotary.rotate(&q, 0)? * self.scale)?;
        let kv = self.rotary.rotate(&kv, 0)?;
        let d = q.dim(D::Minus1)?;
        let bh = b * h;
        let q = q.reshape((bh, len, d))?;
        let kv = kv.reshape((bh, len, d))?;
        // Per-(b, h) mask: (bh, len).
        let mask = mask
            .map(|m| {
                m.unsqueeze(1)?
                    .broadcast_as((b, h, len))?
                    .reshape((bh, len))
            })
            .transpose()?;

        // Local attention.
        let (back, fwd) = (1, usize::from(!self.causal));
        let span = back + fwd + 1;
        let lq = q.reshape((bh, windows, w, d))?;
        let lkv = Self::look_around(&kv.reshape((bh, windows, w, d))?, back, fwd, -1.0)?;
        let lkv = self.local_norm.forward(&lkv)?;
        let mut lsim = mm(&lq, &lkv.t()?)?; // (bh, W, w, w*span)

        // Global tokens from the dynamic projection.
        let gkv = if self.causal {
            let segs = len / s;
            let g = kv.reshape((bh, segs, s, d))?;
            let mut p = self.to_dynamic_proj.forward(&g)?; // (bh, segs, s, r)
            if let Some(m) = &mask {
                let cond = m.reshape((bh, segs, s, 1))?.eq(0u8)?;
                p = masked_fill(&p, &cond, MASK_VALUE)?;
            }
            let p = softmax_f32(&p, D::Minus2)?;
            let r = p.dim(D::Minus1)?;
            mm(&p.t()?, &g)?.reshape((bh, segs * r, d))?
        } else {
            let mut p = self.to_dynamic_proj.forward(&kv)?; // (bh, len, r)
            if let Some(m) = &mask {
                p = masked_fill(&p, &m.reshape((bh, len, 1))?.eq(0u8)?, MASK_VALUE)?;
            }
            let p = softmax_f32(&p, D::Minus2)?;
            mm(&p.t()?, &kv)?
        };
        let gkv = self.global_norm.forward(&gkv)?;
        let num_global = gkv.dim(1)?;
        let mut gsim = mm(&q, &gkv.t()?)?; // (bh, len, R)

        if let Some(m) = &mask {
            let lm = Self::look_around(
                &m.to_dtype(DType::F32)?.reshape((bh, windows, w))?,
                back,
                fwd,
                0.0,
            )?;
            let cond = lm.eq(0f64)?.reshape((bh, windows, 1, w * span))?;
            lsim = masked_fill(&lsim, &cond, MASK_VALUE)?;
        }
        // Out-of-range neighbour windows.
        let pad_cond: Vec<u8> = (0..windows)
            .flat_map(|win| {
                (0..span).flat_map(move |o| {
                    let kw = win as isize - back as isize + o as isize;
                    std::iter::repeat_n(u8::from(kw < 0 || kw >= windows as isize), w)
                })
            })
            .collect();
        let pad_cond = Tensor::from_vec(pad_cond, (windows, 1, w * span), x.device())?;
        lsim = masked_fill(&lsim, &pad_cond, MASK_VALUE)?;

        if self.causal {
            let r = num_global / (len / s);
            let g_cond: Vec<u8> = (0..len)
                .flat_map(|i| (0..num_global).map(move |c| u8::from(i < (c / r + 1) * s - 1)))
                .collect();
            gsim = masked_fill(
                &gsim,
                &Tensor::from_vec(g_cond, (len, num_global), x.device())?,
                MASK_VALUE,
            )?;
            lsim = masked_fill(&lsim, &causal_mask(w, w * span, x.device())?, MASK_VALUE)?;
        }

        let gsim = gsim.reshape((bh, windows, w, num_global))?;
        let sim = Tensor::cat(&[&gsim, &lsim], D::Minus1)?;
        let attn = softmax_last_dim_f32(&sim)?;
        let gv = gkv
            .unsqueeze(1)?
            .broadcast_as((bh, windows, num_global, d))?;
        let v = Tensor::cat(&[&gv, &lkv], 2)?;
        let out = mm(&attn, &v)?.reshape((b, h, len, d))?;
        let out = merge_heads(&out)?.narrow(1, 0, n)?;
        self.to_out.forward(&out)
    }
}
