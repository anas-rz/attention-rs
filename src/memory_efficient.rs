//! Memory-efficient attention (Rabe & Staats, "Self-attention Does Not Need O(n²) Memory"),
//! following `memory-efficient-attention-pytorch`: queries and keys are processed in buckets and
//! combined with a numerically stable online softmax, so the full `(i, j)` matrix is never built.
//! The result is *exact* (identical to standard attention up to float error).

use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias};

use crate::SelfAttention;
use crate::utils::{MASK_VALUE, causal_mask, masked_fill, merge_heads, mm, split_heads};

/// Chunked exact attention. `q`: `(b, h, i, d)`, `k`/`v`: `(b, h, j, d)`, `mask`: `(b, j)` keep-mask.
pub fn memory_efficient_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    q_bucket_size: usize,
    k_bucket_size: usize,
) -> Result<Tensor> {
    let (b, _h, i, d) = q.dims4()?;
    let j = k.dim(2)?;
    let scale = 1.0 / (d as f64).sqrt();
    let q = (q * scale)?;
    let offset = j.saturating_sub(i); // right-align queries to keys for causal masking
    let full_causal = if causal {
        Some(causal_mask(i, j, q.device())?)
    } else {
        None
    };

    let mut q_outs = Vec::new();
    for qs in (0..i).step_by(q_bucket_size) {
        let ql = q_bucket_size.min(i - qs);
        let qc = q.narrow(2, qs, ql)?;

        let mut acc: Option<Tensor> = None; // (b, h, ql, d) un-normalised weighted values
        let mut row_sum: Option<Tensor> = None; // (b, h, ql, 1)
        let mut row_max: Option<Tensor> = None; // (b, h, ql, 1)

        for ks in (0..j).step_by(k_bucket_size) {
            let kl = k_bucket_size.min(j - ks);
            // Skip key buckets that lie entirely in the future of every query in this bucket.
            if causal && ks > qs + ql - 1 + offset {
                break;
            }
            let kc = k.narrow(2, ks, kl)?;
            let vc = v.narrow(2, ks, kl)?;
            let mut sim = mm(&qc, &kc.t()?)?;

            if let Some(mask) = mask {
                let m = mask.narrow(1, ks, kl)?.eq(0u8)?.reshape((b, 1, 1, kl))?;
                sim = masked_fill(&sim, &m, MASK_VALUE)?;
            }
            if let Some(cm) = &full_causal {
                let cm = cm.narrow(0, qs, ql)?.narrow(1, ks, kl)?;
                sim = masked_fill(&sim, &cm, MASK_VALUE)?;
            }

            let block_max = sim.max_keepdim(D::Minus1)?;
            let new_max = match &row_max {
                Some(m) => m.maximum(&block_max)?,
                None => block_max,
            };
            let exp_sim = sim.broadcast_sub(&new_max)?.exp()?;
            let block_sum = exp_sim.sum_keepdim(D::Minus1)?;
            let block_out = mm(&exp_sim, &vc)?;

            (acc, row_sum) = match (acc, row_sum, &row_max) {
                (Some(a), Some(s), Some(old_max)) => {
                    let correction = (old_max - &new_max)?.exp()?;
                    (
                        Some((a.broadcast_mul(&correction)? + block_out)?),
                        Some((s.broadcast_mul(&correction)? + block_sum)?),
                    )
                }
                _ => (Some(block_out), Some(block_sum)),
            };
            row_max = Some(new_max);
        }
        let acc = acc.expect("at least one key bucket");
        let row_sum = row_sum.expect("at least one key bucket");
        q_outs.push(acc.broadcast_div(&row_sum)?);
    }
    Tensor::cat(&q_outs, 2)
}

#[derive(Debug, Clone)]
pub struct MemoryEfficientAttention {
    heads: usize,
    causal: bool,
    q_bucket_size: usize,
    k_bucket_size: usize,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

impl MemoryEfficientAttention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        causal: bool,
        q_bucket_size: usize,
        k_bucket_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            causal,
            q_bucket_size,
            k_bucket_size,
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, inner * 2, vb.pp("to_kv"))?,
            to_out: linear_no_bias(inner, dim, vb.pp("to_out"))?,
        })
    }
}

impl SelfAttention for MemoryEfficientAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let kv = self.to_kv.forward(x)?.chunk(2, D::Minus1)?;
        let k = split_heads(&kv[0], self.heads)?;
        let v = split_heads(&kv[1], self.heads)?;
        let out = memory_efficient_attention(
            &q,
            &k,
            &v,
            mask,
            self.causal,
            self.q_bucket_size,
            self.k_bucket_size,
        )?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
