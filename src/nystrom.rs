//! Nyström attention (Xiong et al., "Nyströmformer"), following lucidrains' `nystrom-attention`:
//! the softmax matrix is approximated from `m` landmark (segment-mean) queries/keys,
//! `softmax(QK̃ᵀ) · pinv(softmax(Q̃K̃ᵀ)) · softmax(Q̃Kᵀ) V`, with an iterative Moore–Penrose
//! pseudo-inverse and an optional depthwise-conv residual on the values.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{Conv1d, Conv1dConfig, Linear, Module, VarBuilder, init, linear, linear_no_bias};

use crate::SelfAttention;
use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, split_heads};

/// Iterative Moore–Penrose pseudo-inverse (Razavi et al.) of a batch of square matrices `(..., n, n)`.
pub fn moore_penrose_iter_pinv(x: &Tensor, iters: usize) -> Result<Tensor> {
    let n = x.dim(D::Minus1)?;
    let abs = x.abs()?;
    let col_max = abs
        .sum_keepdim(D::Minus1)?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()? as f64;
    let row_max = abs
        .sum_keepdim(D::Minus2)?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()? as f64;
    let mut z = (x.t()?.contiguous()? / (col_max * row_max))?;
    let eye = Tensor::eye(n, DType::F32, x.device())?.to_dtype(x.dtype())?;
    for _ in 0..iters {
        // z = 0.25 · z (13I − xz (15I − xz (7I − xz)))
        let xz = mm(x, &z)?;
        let t1 = (eye.affine(7.0, 0.0)?.broadcast_as(xz.shape())? - &xz)?;
        let t2 = (eye.affine(15.0, 0.0)?.broadcast_as(xz.shape())? - mm(&xz, &t1)?)?;
        let t3 = (eye.affine(13.0, 0.0)?.broadcast_as(xz.shape())? - mm(&xz, &t2)?)?;
        z = (mm(&z, &t3)? * 0.25)?;
    }
    Ok(z)
}

#[derive(Debug, Clone)]
pub struct NystromAttention {
    heads: usize,
    dim_head: usize,
    num_landmarks: usize,
    pinv_iterations: usize,
    eps: f64,
    to_qkv: Linear,
    to_out: Linear,
    res_conv: Option<Conv1d>,
}

impl NystromAttention {
    /// lucidrains defaults: `num_landmarks = 256`, `pinv_iterations = 6`, `residual = true`,
    /// `residual_conv_kernel = 33`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        num_landmarks: usize,
        pinv_iterations: usize,
        residual: bool,
        residual_conv_kernel: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let res_conv = if residual {
            let cfg = Conv1dConfig {
                padding: residual_conv_kernel / 2,
                groups: heads,
                ..Default::default()
            };
            // Stored as PyTorch's `Conv2d(heads, heads, (k, 1), groups=heads)` weight: (h, 1, k, 1).
            let w = vb.pp("res_conv").get_with_hints(
                (heads, 1, residual_conv_kernel, 1),
                "weight",
                init::DEFAULT_KAIMING_NORMAL,
            )?;
            let w = w.reshape((heads, 1, residual_conv_kernel))?;
            Some(Conv1d::new(w, None, cfg))
        } else {
            None
        };
        Ok(Self {
            heads,
            dim_head,
            num_landmarks,
            pinv_iterations,
            eps: 1e-8,
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            // `nn.Sequential(nn.Linear(inner, dim), nn.Dropout)` in PyTorch.
            to_out: linear(inner, dim, vb.pp("to_out").pp("0"))?,
            res_conv,
        })
    }

    /// Depthwise conv over the sequence, per head (lucidrains uses a `(k, 1)` Conv2d with groups = heads).
    fn residual(&self, conv: &Conv1d, v: &Tensor) -> Result<Tensor> {
        let (b, h, n, d) = v.dims4()?;
        let x = v
            .permute((0, 3, 1, 2))?
            .contiguous()?
            .reshape((b * d, h, n))?;
        conv.forward(&x)?
            .reshape((b, d, h, n))?
            .permute((0, 2, 3, 1))?
            .contiguous()
    }
}

/// `(b, i)` and `(b, j)` keep-masks → `(b, 1, i, j)` "is masked" condition.
fn pair_cond(mi: &Tensor, mj: &Tensor) -> Result<Tensor> {
    let (b, i) = mi.dims2()?;
    let j = mj.dim(1)?;
    let keep = mi
        .reshape((b, 1, i, 1))?
        .broadcast_mul(&mj.reshape((b, 1, 1, j))?)?;
    keep.eq(0f64)
}

impl SelfAttention for NystromAttention {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (_b, n, _) = x.dims3()?;
        let m = self.num_landmarks;
        // Pad at the front so the length is a multiple of the number of landmarks.
        let pad = (m - n % m) % m;
        let (x, mask) = if pad > 0 {
            (
                x.pad_with_zeros(1, pad, 0)?,
                mask.map(|mk| mk.pad_with_zeros(1, pad, 0)).transpose()?,
            )
        } else {
            (x.clone(), mask.cloned())
        };
        let padded_n = n + pad;

        let qkv = self.to_qkv.forward(&x)?.chunk(3, D::Minus1)?;
        let mut q = split_heads(&qkv[0], self.heads)?;
        let mut k = split_heads(&qkv[1], self.heads)?;
        let mut v = split_heads(&qkv[2], self.heads)?;
        let (b, h, _, d) = q.dims4()?;

        // Zero out masked positions in q, k, v.
        let maskf = mask.as_ref().map(|mk| mk.to_dtype(q.dtype())).transpose()?;
        if let Some(mf) = &maskf {
            let keep = mf.reshape((b, 1, padded_n, 1))?;
            q = q.broadcast_mul(&keep)?;
            k = k.broadcast_mul(&keep)?;
            v = v.broadcast_mul(&keep)?;
        }
        let q = (q * (self.dim_head as f64).powf(-0.5))?;

        // Landmarks: (masked) mean over consecutive segments of length l.
        let l = padded_n.div_ceil(m);
        let q_sum = q.reshape((b, h, m, l, d))?.sum(3)?;
        let k_sum = k.reshape((b, h, m, l, d))?.sum(3)?;
        let (q_land, k_land, mask_land) = match &maskf {
            Some(mf) => {
                let land_sum = mf.reshape((b, m, l))?.sum(2)?; // (b, m)
                let divisor = (land_sum.reshape((b, 1, m, 1))? + self.eps)?;
                (
                    q_sum.broadcast_div(&divisor)?,
                    k_sum.broadcast_div(&divisor)?,
                    Some(land_sum.gt(0f64)?.to_dtype(mf.dtype())?),
                )
            }
            None => ((q_sum / l as f64)?, (k_sum / l as f64)?, None),
        };

        let mut sim1 = mm(&q, &k_land.t()?)?;
        let mut sim2 = mm(&q_land, &k_land.t()?)?;
        let mut sim3 = mm(&q_land, &k.t()?)?;
        if let (Some(mf), Some(ml)) = (&maskf, &mask_land) {
            sim1 = masked_fill(&sim1, &pair_cond(mf, ml)?, MASK_VALUE)?;
            sim2 = masked_fill(&sim2, &pair_cond(ml, ml)?, MASK_VALUE)?;
            sim3 = masked_fill(&sim3, &pair_cond(ml, mf)?, MASK_VALUE)?;
        }

        let attn1 = softmax_last_dim(&sim1)?;
        let attn2 = softmax_last_dim(&sim2)?;
        let attn3 = softmax_last_dim(&sim3)?;
        let attn2_inv = moore_penrose_iter_pinv(&attn2, self.pinv_iterations)?;

        let mut out = mm(&mm(&attn1, &attn2_inv)?, &mm(&attn3, &v)?)?;
        if let Some(conv) = &self.res_conv {
            out = (out + self.residual(conv, &v)?)?;
        }
        let out = self.to_out.forward(&merge_heads(&out)?)?;
        out.narrow(1, pad, n)
    }
}
