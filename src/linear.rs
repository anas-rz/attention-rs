//! Linear attention as in lucidrains' `linear-attention-transformer` (Shen et al.,
//! "Efficient Attention: Attention with Linear Complexities"): softmax over the feature dim of
//! queries and over the sequence dim of keys, so `(Q)(KᵀV)` costs O(n·d²) instead of O(n²·d).
//!
//! The causal variant uses positive `exp` key features and prefix sums
//! (Katharopoulos et al., "Transformers are RNNs").

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::cache::{CachedAttention, RecurrentCache};
use crate::utils::{MASK_VALUE, cumsum, masked_fill, merge_heads, mm, softmax_f32, split_heads};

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
    let q = (softmax_f32(q, D::Minus1)? * (d as f64).powf(-0.5))?;
    let k = softmax_f32(&k, D::Minus2)?;
    let context = mm(&k.t()?, &v)?; // (b, h, d, e)
    mm(&q, &context)
}

/// Default chunk size for chunkwise parallel causal linear attention (FlashLinearAttention style).
pub const DEFAULT_LINEAR_CHUNK_SIZE: usize = 64;

/// Chunkwise parallel causal linear attention over feature-mapped `q`, `k` `(b, h, n, d)` and
/// `v` `(b, h, n, e)`, with optional incoming recurrent state `(prev_kv, prev_k_sum)`.
///
/// Splits the sequence into chunks of `chunk_size`, computing intra-chunk attention via batched
/// GEMMs (`B × B`), inter-chunk state summaries `(b, h, n/B, d, e)` (reducing peak memory by
/// `chunk_size×` vs. naive 5D prefix sums), and inter-chunk contributions via batched GEMMs.
///
/// Returns `(output, final_kv_state, final_k_sum)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunkwise_causal_linear_with_state(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    prev_kv: Option<&Tensor>,
    prev_k_sum: Option<&Tensor>,
    chunk_size: usize,
    eps: f64,
    eps_in_ksum: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let orig_dtype = q.dtype();
    let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
    let (q, k, v) = if upcast {
        (
            q.to_dtype(DType::F32)?,
            k.to_dtype(DType::F32)?,
            v.to_dtype(DType::F32)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let (b, h, n, d) = q.dims4()?;
    let e = v.dim(3)?;
    let bsz = chunk_size.max(1).min(n.max(1));
    let pad = (bsz - n % bsz) % bsz;
    let n_pad = n + pad;
    let chunks = n_pad / bsz;
    let bhc = b * h * chunks;

    let (qp, kp, vp) = if pad > 0 {
        (
            q.pad_with_zeros(2, 0, pad)?,
            k.pad_with_zeros(2, 0, pad)?,
            v.pad_with_zeros(2, 0, pad)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };

    let qc = qp.contiguous()?.reshape((bhc, bsz, d))?;
    let kc = kp.contiguous()?.reshape((bhc, bsz, d))?;
    let vc = vp.contiguous()?.reshape((bhc, bsz, e))?;

    // 1. Intra-chunk exact causal linear attention: tril(Q_c K_c^T) V_c.
    let sim = mm(&qc, &kc.t()?)?; // (bhc, bsz, bsz)
    let sim = masked_fill(&sim, &crate::utils::causal_mask(bsz, bsz, q.device())?, 0.0)?;
    let o_intra = mm(&sim, &vc)?.reshape((b, h, chunks, bsz, e))?;
    let z_intra = sim
        .sum_keepdim(D::Minus1)?
        .reshape((b, h, chunks, bsz, 1))?;

    // 2. Per-chunk state summaries (64x smaller than per-token 5D outer products).
    let s_c = mm(&kc.t()?, &vc)?.reshape((b, h, chunks, d, e))?; // (b, h, C, d, e)
    let u_c = kc.sum(1)?.reshape((b, h, chunks, d))?; // (b, h, C, d)

    let (num, den, final_kv, final_k_sum) = if chunks == 1 {
        let s0 = s_c.squeeze(2)?;
        let u0 = u_c.squeeze(2)?;
        let final_kv = match prev_kv {
            Some(p) => (p + &s0)?,
            None => s0,
        };
        let final_k_sum = match prev_k_sum {
            Some(p) => (p + &u0)?,
            None => u0,
        };
        let (o_total, z_total) = match (prev_kv, prev_k_sum) {
            (Some(p_kv), Some(p_k)) => {
                let o_inter = mm(&qp, p_kv)?; // (b, h, n_pad, e)
                let z_inter = qp
                    .broadcast_mul(&p_k.unsqueeze(2)?)?
                    .sum_keepdim(D::Minus1)?; // (b, h, n_pad, 1)
                (
                    (o_intra.reshape((b, h, n_pad, e))? + o_inter)?,
                    (z_intra.reshape((b, h, n_pad, 1))? + z_inter)?,
                )
            }
            _ => (
                o_intra.reshape((b, h, n_pad, e))?,
                z_intra.reshape((b, h, n_pad, 1))?,
            ),
        };
        (
            o_total.narrow(2, 0, n)?,
            z_total.narrow(2, 0, n)?,
            final_kv,
            final_k_sum,
        )
    } else {
        let mut s_incl = cumsum(&s_c, 2)?; // (b, h, C, d, e)
        let mut u_incl = cumsum(&u_c, 2)?; // (b, h, C, d)
        if let Some(p_kv) = prev_kv {
            s_incl = s_incl.broadcast_add(&p_kv.unsqueeze(2)?)?;
        }
        if let Some(p_k) = prev_k_sum {
            u_incl = u_incl.broadcast_add(&p_k.unsqueeze(2)?)?;
        }
        let final_kv = s_incl.narrow(2, chunks - 1, 1)?.squeeze(2)?.contiguous()?;
        let final_k_sum = u_incl.narrow(2, chunks - 1, 1)?.squeeze(2)?.contiguous()?;

        let first_h = match prev_kv {
            Some(p) => p.unsqueeze(2)?,
            None => Tensor::zeros((b, h, 1, d, e), q.dtype(), q.device())?,
        };
        let first_g = match prev_k_sum {
            Some(p) => p.unsqueeze(2)?,
            None => Tensor::zeros((b, h, 1, d), q.dtype(), q.device())?,
        };
        let h_c = Tensor::cat(&[&first_h, &s_incl.narrow(2, 0, chunks - 1)?], 2)?;
        let g_c = Tensor::cat(&[&first_g, &u_incl.narrow(2, 0, chunks - 1)?], 2)?;

        // 3. Inter-chunk contribution via batched GEMM.
        let o_inter =
            mm(&qc, &h_c.contiguous()?.reshape((bhc, d, e))?)?.reshape((b, h, chunks, bsz, e))?;
        let z_inter = qc
            .broadcast_mul(&g_c.contiguous()?.reshape((bhc, 1, d))?)?
            .sum_keepdim(D::Minus1)?
            .reshape((b, h, chunks, bsz, 1))?;
        (
            (o_intra + o_inter)?
                .reshape((b, h, n_pad, e))?
                .narrow(2, 0, n)?,
            (z_intra + z_inter)?
                .reshape((b, h, n_pad, 1))?
                .narrow(2, 0, n)?,
            final_kv,
            final_k_sum,
        )
    };

    let den = if eps_in_ksum {
        // q · (k_sum + eps) = (q · k_sum) + eps * sum(q)
        (den + (q.sum_keepdim(D::Minus1)? * eps)?)?
    } else {
        den.maximum(eps)?
    };
    let out = num.broadcast_div(&den)?;
    let out = if upcast {
        out.to_dtype(orig_dtype)?
    } else {
        out
    };
    Ok((out, final_kv, final_k_sum))
}

/// Chunkwise parallel causal linear attention over already feature-mapped `q`, `k` `(b, h, n, d)`
/// and `v` `(b, h, n, e)`.
pub fn chunkwise_causal_linear_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    chunk_size: usize,
    eps: f64,
) -> Result<Tensor> {
    Ok(chunkwise_causal_linear_with_state(q, k, v, None, None, chunk_size, eps, false)?.0)
}

/// Causal linear attention via chunkwise parallel scan (FlashLinearAttention algorithm).
/// `q`,`k`,`v`: `(b, h, n, d)`.
///
/// Like lucidrains' `causal_linear_attn`, keys use plain `exp(k)` (no max-subtraction, which would
/// make past outputs depend on future keys numerically); keep key logits well below ~80 in f32.
/// The denominator is clamped to at least `eps`.
pub fn causal_linear_attention(q: &Tensor, k: &Tensor, v: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = q.dtype();
    let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
    let (q, k, v) = if upcast {
        (
            q.to_dtype(DType::F32)?,
            k.to_dtype(DType::F32)?,
            v.to_dtype(DType::F32)?,
        )
    } else {
        (q.clone(), k.clone(), v.clone())
    };
    let d = q.dim(D::Minus1)?;
    let q = (softmax_f32(&q, D::Minus1)? * (d as f64).powf(-0.5))?;
    let k = k.exp()?;
    let out = chunkwise_causal_linear_attention(&q, &k, &v, DEFAULT_LINEAR_CHUNK_SIZE, eps)?;
    if upcast {
        out.to_dtype(orig_dtype)
    } else {
        Ok(out)
    }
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

impl CachedAttention for LinearAttention {
    type Cache = RecurrentCache;

    fn new_cache(&self, _max_seq_len: usize) -> Result<Self::Cache> {
        Ok(RecurrentCache::new())
    }

    fn forward_cached(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor> {
        if !self.causal {
            candle_core::bail!("CachedAttention for LinearAttention requires causal = true");
        }
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let mut k = split_heads(&self.to_k.forward(x)?, self.heads)?;
        let mut v = split_heads(&self.to_v.forward(x)?, self.heads)?;
        if let Some(mask) = mask {
            let (b, n) = mask.dims2()?;
            let cond = mask.eq(0u8)?.reshape((b, 1, n, 1))?;
            k = masked_fill(&k, &cond, MASK_VALUE)?;
            v = masked_fill(&v, &cond, 0.0)?;
        }
        let d = q.dim(D::Minus1)?;
        let q = (softmax_f32(&q, D::Minus1)? * (d as f64).powf(-0.5))?;
        let orig_dtype = k.dtype();
        let k = if matches!(orig_dtype, DType::F16 | DType::BF16) {
            k.to_dtype(DType::F32)?.exp()?.to_dtype(orig_dtype)?
        } else {
            k.exp()?
        };
        let out = cache.step(&q, &k, &v, 1e-3, false)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
