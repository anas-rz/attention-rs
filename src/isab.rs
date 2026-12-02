//! Induced Set Attention Block (Lee et al., "Set Transformer"), following lucidrains' `isab-pytorch`:
//! a small set of (learned or given) latents attends to the input set, then the input attends back to
//! the updated latents. Cost is O(n · m) for m latents. Optionally the latents also attend to
//! themselves, and the first step can use inverted (slot-attention style) attention.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::utils::{
    MASK_VALUE, masked_fill, merge_heads, mm, softmax_f32, softmax_last_dim_f32, split_heads,
};

/// `isab_pytorch.Attention`: cross-attention from `x` to `context`.
#[derive(Debug, Clone)]
pub struct IsabAttention {
    heads: usize,
    scale: f64,
    and_self_attend: bool,
    inverted_attention: bool,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

impl IsabAttention {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        and_self_attend: bool,
        inverted_attention: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            and_self_attend,
            inverted_attention,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, inner * 2, vb.pp("to_kv"))?,
            to_out: linear_no_bias(inner, dim, vb.pp("to_out"))?,
        })
    }

    /// `x`: `(b, i, dim)`, `context`: `(b, j, dim)`, `mask`: optional `(b, j)` keep-mask over `context`.
    pub fn forward(&self, x: &Tensor, context: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (context, mask) = if self.and_self_attend {
            let ctx = Tensor::cat(&[x, context], 1)?;
            let mask = mask
                .map(|m| {
                    let ones = Tensor::ones((m.dim(0)?, x.dim(1)?), m.dtype(), m.device())?;
                    Tensor::cat(&[&ones, m], 1)
                })
                .transpose()?;
            (ctx, mask)
        } else {
            (context.clone(), mask.cloned())
        };
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let kv = self.to_kv.forward(&context)?.chunk(2, D::Minus1)?;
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
        let attn = if self.inverted_attention {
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

#[derive(Debug, Clone)]
pub struct Isab {
    latents: Option<Tensor>,
    attn1: IsabAttention,
    attn2: IsabAttention,
}

impl Isab {
    /// Matches `ISAB(dim, heads, num_latents, ...)`. The inner attentions use lucidrains' default
    /// `dim_head = 64`. With `num_latents = None`, latents must be passed to [`Isab::forward`].
    pub fn new(
        dim: usize,
        heads: usize,
        num_latents: Option<usize>,
        latent_self_attend: bool,
        inverted_attention: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let latents = num_latents
            .map(|m| {
                vb.get_with_hints(
                    (m, dim),
                    "latents",
                    Init::Randn {
                        mean: 0.0,
                        stdev: 1.0,
                    },
                )
            })
            .transpose()?;
        Ok(Self {
            latents,
            attn1: IsabAttention::new(
                dim,
                heads,
                64,
                latent_self_attend,
                inverted_attention,
                vb.pp("attn1"),
            )?,
            attn2: IsabAttention::new(dim, heads, 64, false, false, vb.pp("attn2"))?,
        })
    }

    /// Returns `(out, updated_latents)`. `latents`: `(m, dim)` or `(b, m, dim)`, required iff the
    /// module has no learned latents. `mask`: optional `(b, n)` keep-mask over `x`.
    pub fn forward(
        &self,
        x: &Tensor,
        latents: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let b = x.dim(0)?;
        let latents = match (latents, &self.latents) {
            (Some(l), None) => l.clone(),
            (None, Some(l)) => l.clone(),
            _ => {
                candle_core::bail!("pass latents if and only if the module has no learned latents")
            }
        };
        let latents = if latents.rank() == 2 {
            let (m, d) = latents.dims2()?;
            latents
                .unsqueeze(0)?
                .broadcast_as((b, m, d))?
                .contiguous()?
        } else {
            latents
        };
        let latents = self.attn1.forward(&latents, x, mask)?;
        let out = self.attn2.forward(x, &latents, None)?;
        Ok((out, latents))
    }
}
