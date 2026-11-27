//! Linear attention as in lucidrains' `linear-attention-transformer` (Shen et al.,
//! "Efficient Attention: Attention with Linear Complexities"): softmax over the feature dim of
//! queries and over the sequence dim of keys, so `(Q)(KᵀV)` costs O(n·d²) instead of O(n²·d).
//!
//! The causal variant uses positive `exp` key features and prefix sums
//! (Katharopoulos et al., "Transformers are RNNs").

use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias, ops::softmax};

use crate::SelfAttention;
use crate::utils::{MASK_VALUE, cumsum, masked_fill, merge_heads, mm, split_heads};

/// Non-causal linear attention. `q`,`k`,`v`: `(b, h, n, d)`; `mask`: `(b, n)` keep-mask.
pub fn linear_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let d = q.dim(D::Minus1)?;
    let (k, v) = match mask {
        Some(mask) => {
            let (b, n) = mask.dims2()?;
            let cond = mask.eq(0u8)?.reshape((b, 1, n, 1))?;
            (
                masked_fill(k, &cond, MASK_VALUE)?,
                masked_fill(v, &cond, 0.0)?,
            )
        }
        None => (k.clone(), v.clone()),
    };
    let q = (softmax(q, D::Minus1)? * (d as f64).powf(-0.5))?;
    let k = softmax(&k, D::Minus2)?;
    let context = mm(&k.t()?, &v)?; // (b, h, d, e)
    mm(&q, &context)
}

/// Causal linear attention via prefix sums. `q`,`k`,`v`: `(b, h, n, d)`.
///
/// Like lucidrains' `causal_linear_attn`, keys use plain `exp(k)` (no max-subtraction, which would
/// make past outputs depend on future keys numerically); keep key logits well below ~80 in f32.
/// The denominator is clamped to at least `eps`.
pub fn causal_linear_attention(q: &Tensor, k: &Tensor, v: &Tensor, eps: f64) -> Result<Tensor> {
    let d = q.dim(D::Minus1)?;
    let q = (softmax(q, D::Minus1)? * (d as f64).powf(-0.5))?;
    let k = k.exp()?;
    let (b, h, n, e) = v.dims4()?;

    let k_cumsum = cumsum(&k, 2)?; // (b, h, n, d)
    let denom = q.mul(&k_cumsum)?.sum_keepdim(D::Minus1)?.maximum(eps)?; // (b, h, n, 1)

    // Running outer products kᵀv: (b, h, n, d, e)
    let kv = k.unsqueeze(D::Minus1)?.broadcast_mul(&v.unsqueeze(3)?)?;
    let kv = cumsum(&kv, 2)?;
    let q5 = q.unsqueeze(3)?; // (b, h, n, 1, d)
    let num = q5
        .contiguous()?
        .reshape((b * h * n, 1, d))?
        .matmul(&kv.contiguous()?.reshape((b * h * n, d, e))?)?
        .reshape((b, h, n, e))?;
    num.broadcast_div(&denom)
}

#[derive(Debug, Clone)]
pub struct LinearAttention {
    heads: usize,
    causal: bool,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}

impl LinearAttention {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        causal: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            causal,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_k: linear_no_bias(dim, inner, vb.pp("to_k"))?,
            to_v: linear_no_bias(dim, inner, vb.pp("to_v"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
        })
    }
}

impl SelfAttention for LinearAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let k = split_heads(&self.to_k.forward(x)?, self.heads)?;
        let v = split_heads(&self.to_v.forward(x)?, self.heads)?;
        let out = if self.causal {
            let (k, v) = match mask {
                // Masked keys contribute nothing: zero their exp-features via k=-inf, v=0.
                Some(mask) => {
                    let (b, n) = mask.dims2()?;
                    let cond = mask.eq(0u8)?.reshape((b, 1, n, 1))?;
                    (
                        masked_fill(&k, &cond, MASK_VALUE)?,
                        masked_fill(&v, &cond, 0.0)?,
                    )
                }
                None => (k, v),
            };
            causal_linear_attention(&q, &k, &v, 1e-3)?
        } else {
            linear_attention(&q, &k, &v, mask)?
        };
        self.to_out.forward(&merge_heads(&out)?)
    }
}
