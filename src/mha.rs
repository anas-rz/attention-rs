//! Standard multi-head attention (Vaswani et al.) with the common lucidrains knobs:
//! multi-query / grouped-query key-values, rotary embeddings, ALiBi, causal masking and cross-attention.
//!
//! * `kv_heads = heads` → vanilla MHA
//! * `kv_heads = 1` → multi-query attention (Shazeer, 2019)
//! * `1 < kv_heads < heads` → grouped-query attention (Ainslie et al., 2023)
//!
//! Matches `x_transformers.Attention`: interleaved partial rotary (default `dim_head / 2` dims),
//! `(r kvh)` kv-head repetition, and ALiBi with right-aligned queries.

use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};

use crate::SelfAttention;
use crate::positional::{RotaryEmbedding, RotaryLayout, alibi_bias};
use crate::utils::{merge_heads, repeat_kv, scaled_dot_product_attention, split_heads};

#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    /// Number of key/value heads. `None` means `heads`.
    pub kv_heads: Option<usize>,
    pub causal: bool,
    pub rotary: bool,
    /// Rotary features per head. `None` means `dim_head / 2` (x-transformers' default).
    pub rotary_dim: Option<usize>,
    pub alibi: bool,
    /// Feature dim of the cross-attention context. `None` means `dim`.
    pub dim_context: Option<usize>,
}

impl AttentionConfig {
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            kv_heads: None,
            causal: false,
            rotary: false,
            rotary_dim: None,
            alibi: false,
            dim_context: None,
        }
    }
    pub fn causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }
    pub fn kv_heads(mut self, kv_heads: usize) -> Self {
        self.kv_heads = Some(kv_heads);
        self
    }
    pub fn rotary(mut self, rotary: bool) -> Self {
        self.rotary = rotary;
        self
    }
    pub fn rotary_dim(mut self, rotary_dim: usize) -> Self {
        self.rotary = true;
        self.rotary_dim = Some(rotary_dim);
        self
    }
    pub fn alibi(mut self, alibi: bool) -> Self {
        self.alibi = alibi;
        self
    }
    pub fn dim_context(mut self, dim_context: usize) -> Self {
        self.dim_context = Some(dim_context);
        self
    }
}

#[derive(Debug, Clone)]
pub struct Attention {
    cfg: AttentionConfig,
    kv_heads: usize,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    rotary: Option<RotaryEmbedding>,
}

impl Attention {
    pub fn new(cfg: AttentionConfig, vb: VarBuilder) -> Result<Self> {
        let kv_heads = cfg.kv_heads.unwrap_or(cfg.heads);
        assert!(
            cfg.heads.is_multiple_of(kv_heads),
            "heads ({}) must be divisible by kv_heads ({kv_heads})",
            cfg.heads
        );
        let dim_ctx = cfg.dim_context.unwrap_or(cfg.dim);
        let inner = cfg.heads * cfg.dim_head;
        let kv_inner = kv_heads * cfg.dim_head;
        let rotary = cfg
            .rotary
            .then(|| {
                RotaryEmbedding::with_layout(
                    cfg.rotary_dim.unwrap_or(cfg.dim_head / 2),
                    10_000.0,
                    RotaryLayout::Interleaved,
                    vb.device(),
                )
            })
            .transpose()?;
        Ok(Self {
            to_q: linear_no_bias(cfg.dim, inner, vb.pp("to_q"))?,
            to_k: linear_no_bias(dim_ctx, kv_inner, vb.pp("to_k"))?,
            to_v: linear_no_bias(dim_ctx, kv_inner, vb.pp("to_v"))?,
            to_out: linear_no_bias(inner, cfg.dim, vb.pp("to_out"))?,
            kv_heads,
            rotary,
            cfg,
        })
    }

    /// `x`: `(b, i, dim)`; `context`: optional `(b, j, dim_context)` for cross-attention;
    /// `mask`: optional `(b, j)` key keep-mask. In self-attention (no `context`) the mask also
    /// zeroes the outputs at masked positions, as x-transformers does.
    pub fn forward_with_context(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let kv_input = context.unwrap_or(x);
        let q = split_heads(&self.to_q.forward(x)?, self.cfg.heads)?;
        let k = split_heads(&self.to_k.forward(kv_input)?, self.kv_heads)?;
        let v = split_heads(&self.to_v.forward(kv_input)?, self.kv_heads)?;

        let (q, k) = match &self.rotary {
            Some(rot) => {
                let (i, j) = (q.dim(2)?, k.dim(2)?);
                (rot.rotate(&q, j.saturating_sub(i))?, rot.rotate(&k, 0)?)
            }
            None => (q, k),
        };

        let n_rep = self.cfg.heads / self.kv_heads;
        let (k, v) = (repeat_kv(&k, n_rep)?, repeat_kv(&v, n_rep)?);

        let bias = if self.cfg.alibi {
            Some(alibi_bias(
                self.cfg.heads,
                q.dim(2)?,
                k.dim(2)?,
                x.device(),
            )?)
        } else {
            None
        };

        let out =
            scaled_dot_product_attention(&q, &k, &v, mask, self.cfg.causal, bias.as_ref(), None)?;
        let out = self.to_out.forward(&merge_heads(&out)?)?;
        match (mask, context) {
            // Like x-transformers, a self-attention mask also zeroes the outputs of masked queries.
            (Some(mask), None) => {
                let (b, n) = mask.dims2()?;
                out.broadcast_mul(&mask.to_dtype(out.dtype())?.reshape((b, n, 1))?)
            }
            _ => Ok(out),
        }
    }
}

impl SelfAttention for Attention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        self.forward_with_context(x, None, mask)
    }
}
