//! Fastformer additive attention (Wu et al., "Fastformer: Additive Attention Can Be All You Need"),
//! following lucidrains' `fast-transformer-pytorch`: queries are pooled into one global query by
//! additive attention, keys are modulated by it and pooled into a global key, which modulates the
//! values. Linear in sequence length; non-causal.

use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias, ops::softmax_last_dim};

use crate::SelfAttention;
use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{MASK_VALUE, masked_fill, merge_heads, split_heads};

#[derive(Debug, Clone)]
pub struct Fastformer {
    heads: usize,
    scale: f64,
    to_qkv: Linear,
    to_q_attn_logits: Linear,
    to_k_attn_logits: Linear,
    to_r: Linear,
    to_out: Linear,
    rotary: Option<RotaryEmbedding>,
}

impl Fastformer {
    /// `rotary` matches `FastTransformer(..., absolute_pos_emb=False)`: interleaved RoPE on
    /// `dim_head / 2` features of q, k and v, with adjacent feature pairs summed before the key and
    /// value projections.
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        rotary: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let div = if rotary { 2 } else { 1 };
        let rotary = rotary
            .then(|| {
                RotaryEmbedding::with_layout(
                    dim_head / 2,
                    10_000.0,
                    RotaryLayout::Interleaved,
                    vb.device(),
                )
            })
            .transpose()?;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            to_q_attn_logits: linear_no_bias(dim_head, 1, vb.pp("to_q_attn_logits"))?,
            to_k_attn_logits: linear_no_bias(dim_head / div, 1, vb.pp("to_k_attn_logits"))?,
            to_r: linear(dim_head / div, dim_head, vb.pp("to_r"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
            rotary,
        })
    }

    /// Additive attention pooling over the sequence: `(b, h, n, d) -> (b, h, 1, d)`.
    fn pool(
        &self,
        logits_from: &Tensor,
        proj: &Linear,
        values: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut logits = (proj.forward(logits_from)?.squeeze(D::Minus1)? * self.scale)?; // (b, h, n)
        if let Some(mask) = mask {
            let (b, n) = mask.dims2()?;
            logits = masked_fill(&logits, &mask.eq(0u8)?.reshape((b, 1, n))?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim(&logits.contiguous()?)?;
        attn.unsqueeze(D::Minus1)?
            .broadcast_mul(values)?
            .sum_keepdim(2)
    }

    /// `'b h n (d r) -> b h n d'` sum over adjacent feature pairs.
    fn sum_pairs(t: &Tensor) -> Result<Tensor> {
        let (b, h, n, d) = t.dims4()?;
        t.contiguous()?.reshape((b, h, n, d / 2, 2))?.sum(D::Minus1)
    }
}

impl SelfAttention for Fastformer {
    /// Non-causal. `mask` masks both the query and the key pooling.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let q = split_heads(&qkv[0], self.heads)?;
        let k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;
        let (q_aggr, k_aggr, v_aggr) = match &self.rotary {
            Some(rot) => (rot.rotate(&q, 0)?, rot.rotate(&k, 0)?, rot.rotate(&v, 0)?),
            None => (q.clone(), k.clone(), v.clone()),
        };

        let global_q = self.pool(&q, &self.to_q_attn_logits, &q_aggr, mask)?;
        // Keys are modulated in their un-rotated form, as in the PyTorch code.
        let mut k = k.broadcast_mul(&global_q)?;
        if self.rotary.is_some() {
            k = Self::sum_pairs(&k)?;
        }
        let global_k = self.pool(&k, &self.to_k_attn_logits, &k_aggr, mask)?;

        let mut u = v_aggr.broadcast_mul(&global_k)?;
        if self.rotary.is_some() {
            u = Self::sum_pairs(&u)?;
        }
        let r = (self.to_r.forward(&u)? + q)?;
        self.to_out.forward(&merge_heads(&r)?)
    }
}
