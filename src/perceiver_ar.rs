//! Perceiver AR prefix attention (Hawthorne et al., "General-purpose, long-context autoregressive
//! modeling with Perceiver AR"), following lucidrains' `perceiver-ar-pytorch` (`CausalPrefixAttention`).
//! The last `n` positions of a long sequence are the queries; they attend causally to a long prefix
//! plus themselves, so cost is O(n · (prefix + n)) and later layers only see the `n` latents.
//!
//! Matches the PyTorch module: separate LayerNorms on the queries and the prefix, one shared key/value
//! projection, and half-split rotary (PerceiverAR uses `max(32, dim_head / 2)` dims) over absolute
//! positions, with keys at `0..prefix + n` and queries at `prefix..prefix + n`.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias};

use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{merge_heads, scaled_dot_product_attention, split_heads};

#[derive(Debug, Clone)]
pub struct CausalPrefixAttention {
    heads: usize,
    scale: f64,
    norm: LayerNorm,
    context_norm: LayerNorm,
    rotary: Option<RotaryEmbedding>,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

impl CausalPrefixAttention {
    /// `rotary_dim`: rotated features per head (`PerceiverAR` passes `max(32, dim_head / 2)`), or
    /// `None` for no rotary. lucidrains defaults: `heads = 8`, `dim_head = 64`.
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        rotary_dim: Option<usize>,
        vb: VarBuilder,
    ) -> Result<Self> {
        if let Some(r) = rotary_dim
            && r > dim_head
        {
            candle_core::bail!("rotary_dim ({r}) must not exceed dim_head ({dim_head})");
        }
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            context_norm: layer_norm(dim, 1e-5, vb.pp("context_norm"))?,
            rotary: rotary_dim
                .map(|r| {
                    RotaryEmbedding::with_layout(r, 10_000.0, RotaryLayout::HalfSplit, vb.device())
                })
                .transpose()?,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, inner * 2, vb.pp("to_kv"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
        })
    }

    /// `x`: `(b, n, dim)` the query positions; `prefix`: `(b, p, dim)` the positions before them;
    /// `prefix_mask`: optional `(b, p)` keep-mask over the prefix.
    pub fn forward(
        &self,
        x: &Tensor,
        prefix: &Tensor,
        prefix_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let p = prefix.dim(1)?;
        let x = self.norm.forward(x)?;
        let prefix = self.context_norm.forward(prefix)?;

        let q = split_heads(&self.to_q.forward(&x)?, self.heads)?;
        let kv_x = self.to_kv.forward(&x)?.chunk(2, D::Minus1)?;
        let kv_p = self.to_kv.forward(&prefix)?.chunk(2, D::Minus1)?;
        let k = split_heads(&Tensor::cat(&[&kv_p[0], &kv_x[0]], 1)?, self.heads)?;
        let v = split_heads(&Tensor::cat(&[&kv_p[1], &kv_x[1]], 1)?, self.heads)?;

        let q = (q * self.scale)?;
        let (q, k) = match &self.rotary {
            Some(rot) => (rot.rotate(&q, p)?, rot.rotate(&k, 0)?),
            None => (q, k),
        };
        // The query positions themselves are always visible.
        let mask = prefix_mask
            .map(|m| Tensor::cat(&[m, &Tensor::ones((b, n), DType::U8, m.device())?], 1))
            .transpose()?;
        let out = scaled_dot_product_attention(&q, &k, &v, mask.as_ref(), true, None, Some(1.0))?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
