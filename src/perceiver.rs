//! Perceiver attention (Jaegle et al., "Perceiver"), following lucidrains' `perceiver-pytorch`:
//! `PreNorm(Attention)` as used in `PerceiverBlock`. A small latent array cross-attends to a long
//! input (cost O(n · m) for m latents), then the latents self-attend with the same module.
//!
//! Options: `queries_contribute_kv` (the latents join the key/value set, Perceiver IO style) and
//! inverted attention (softmax over the queries, then L1-renormalised over keys, as in slot
//! attention), selected per call as in the PyTorch module.

use candle_core::{D, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias};

use crate::utils::{
    MASK_VALUE, masked_fill, merge_heads, mm, softmax_f32, softmax_last_dim_f32, split_heads,
};

#[derive(Debug, Clone)]
pub struct PerceiverAttention {
    heads: usize,
    scale: f64,
    queries_contribute_kv: bool,
    /// `PreNorm`'s `norm` and (for cross-attention) `norm_context`.
    norm: Option<(LayerNorm, Option<LayerNorm>)>,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

impl PerceiverAttention {
    /// `context_dim`: `Some` for cross-attention (`PreNorm(..., context_dim)` then normalises the
    /// context too); `None` for latent self-attention. With `prenorm`, parameters are loaded as
    /// `PreNorm` stores them (`norm`, `norm_context`, `fn.*`); without it, as the bare `Attention`.
    /// lucidrains defaults: cross `heads = 1`, latent `heads = 8`, `dim_head = 64`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        context_dim: Option<usize>,
        heads: usize,
        dim_head: usize,
        queries_contribute_kv: bool,
        prenorm: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let ctx_dim = context_dim.unwrap_or(dim);
        if queries_contribute_kv && ctx_dim != dim {
            candle_core::bail!(
                "queries_contribute_kv requires context_dim ({ctx_dim}) == dim ({dim})"
            );
        }
        let inner = heads * dim_head;
        let norm = prenorm
            .then(|| -> Result<_> {
                Ok((
                    layer_norm(dim, 1e-5, vb.pp("norm"))?,
                    context_dim
                        .map(|c| layer_norm(c, 1e-5, vb.pp("norm_context")))
                        .transpose()?,
                ))
            })
            .transpose()?;
        let avb = if prenorm { vb.pp("fn") } else { vb };
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            queries_contribute_kv,
            norm,
            to_q: linear_no_bias(dim, inner, avb.pp("to_q"))?,
            to_kv: linear_no_bias(ctx_dim, inner * 2, avb.pp("to_kv"))?,
            to_out: linear(inner, dim, avb.pp("to_out"))?,
        })
    }

    /// `x`: `(b, i, dim)`; `context`: optional `(b, j, context_dim)` (self-attention when `None`);
    /// `mask`: optional `(b, j)` keep-mask over the keys (the context, or `x` itself).
    /// Outputs are not masked, as in PyTorch.
    pub fn forward_with_context(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
        inverted_attention: bool,
    ) -> Result<Tensor> {
        let (x, context) = match &self.norm {
            Some((norm, norm_ctx)) => {
                let x = norm.forward(x)?;
                let ctx = match (context, norm_ctx) {
                    (Some(c), Some(nc)) => Some(nc.forward(c)?),
                    (c, _) => c.cloned(),
                };
                (x, ctx)
            }
            None => (x.clone(), context.cloned()),
        };
        let (kv_input, mask) = match (&context, self.queries_contribute_kv) {
            (Some(ctx), true) => {
                let mask = mask
                    .map(|m| {
                        let ones = Tensor::ones((m.dim(0)?, x.dim(1)?), m.dtype(), m.device())?;
                        Tensor::cat(&[&ones, m], 1)
                    })
                    .transpose()?;
                (Tensor::cat(&[&x, ctx], 1)?, mask)
            }
            (Some(ctx), false) => (ctx.clone(), mask.cloned()),
            (None, _) => (x.clone(), mask.cloned()),
        };

        let q = split_heads(&self.to_q.forward(&x)?, self.heads)?;
        let kv = self.to_kv.forward(&kv_input)?.chunk(2, D::Minus1)?;
        let (k, v) = (
            split_heads(&kv[0], self.heads)?,
            split_heads(&kv[1], self.heads)?,
        );
        let mut sim = (mm(&q, &k.t()?)? * self.scale)?;
        let cond = mask
            .as_ref()
            .map(|m| {
                let (b, j) = m.dims2()?;
                m.eq(0u8)?.reshape((b, 1, 1, j))
            })
            .transpose()?;
        if let Some(cond) = &cond {
            sim = masked_fill(&sim, cond, MASK_VALUE)?;
        }
        let attn = if inverted_attention {
            // Softmax over the queries, then renormalise over keys (L1, eps 1e-8).
            let mut attn = softmax_f32(&sim, D::Minus2)?;
            if let Some(cond) = &cond {
                attn = masked_fill(&attn, cond, 0.0)?;
            }
            let l1 = attn.abs()?.sum_keepdim(D::Minus1)?.maximum(1e-8)?;
            attn.broadcast_div(&l1)?
        } else {
            softmax_last_dim_f32(&sim)?
        };
        self.to_out.forward(&merge_heads(&mm(&attn, &v)?)?)
    }
}

impl crate::SelfAttention for PerceiverAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        self.forward_with_context(x, None, mask, false)
    }
}
