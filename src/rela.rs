//! Rectified linear attention (Zhang et al., "Sparse Attention with Linear Units"), following
//! lucidrains' `rela-transformer`: softmax is replaced by `relu` (optionally squared), and each
//! head's output is normalised with a gated RMSNorm. The module also pre-normalises its input.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::utils::{causal_mask, masked_fill, merge_heads, mm, split_heads};

/// `x / max(‖x‖·dim^-0.5, eps) · g · sigmoid(x · w)` (rela-transformer's `GatedRMSNorm`).
#[derive(Debug, Clone)]
pub struct GatedRmsNorm {
    w: Tensor,
    g: Tensor,
    scale: f64,
    eps: f64,
}

impl GatedRmsNorm {
    pub fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            w: vb.get_with_hints(dim, "w", Init::Const(1.0))?,
            g: vb.get_with_hints(dim, "g", Init::Const(1.0))?,
            scale: (dim as f64).powf(-0.5),
            eps: 1e-8,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let norm = (x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? * self.scale)?.maximum(self.eps)?;
        let normed = x.broadcast_div(&norm)?.broadcast_mul(&self.g)?;
        normed.mul(&candle_nn::ops::sigmoid(&x.broadcast_mul(&self.w)?)?)
    }
}

#[derive(Debug, Clone)]
pub struct ReLA {
    heads: usize,
    scale: f64,
    causal: bool,
    relu_squared: bool,
    norm: GatedRmsNorm,
    to_qkv: Linear,
    /// `(mem_k, mem_v)`, each `(num_memory_kv, heads * dim_head)`.
    mem_kv: Option<(Tensor, Tensor)>,
    norm_values: GatedRmsNorm,
    to_out: Linear,
}

impl ReLA {
    /// lucidrains defaults: `causal = true`, `num_memory_kv = 0`, `relu_squared = false`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        causal: bool,
        num_memory_kv: usize,
        relu_squared: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        let mem_kv = if num_memory_kv > 0 {
            let init = Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            };
            Some((
                vb.get_with_hints((num_memory_kv, inner), "mem_k", init)?,
                vb.get_with_hints((num_memory_kv, inner), "mem_v", init)?,
            ))
        } else {
            None
        };
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            causal,
            relu_squared,
            norm: GatedRmsNorm::new(dim, vb.pp("norm"))?,
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            mem_kv,
            norm_values: GatedRmsNorm::new(dim_head, vb.pp("norm_values"))?,
            // `nn.Sequential(nn.Linear(inner, dim))` in PyTorch.
            to_out: linear(inner, dim, vb.pp("to_out").pp("0"))?,
        })
    }
}

impl SelfAttention for ReLA {
    /// `mask`: `(b, n)` keep-mask over the sequence. Memory slots are always kept. (The PyTorch
    /// module expects the mask to already include the memory slots and fails otherwise.)
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let b = x.dim(0)?;
        let x = self.norm.forward(x)?;
        let qkv = self.to_qkv.forward(&x)?.chunk(3, D::Minus1)?;
        let (mut k, mut v) = (qkv[1].clone(), qkv[2].clone());
        let mut mask = mask.cloned();
        if let Some((mk, mv)) = &self.mem_kv {
            let m = mk.dim(0)?;
            let expand = |t: &Tensor| t.unsqueeze(0)?.broadcast_as((b, m, t.dim(1)?));
            k = Tensor::cat(&[&expand(mk)?, &k], 1)?;
            v = Tensor::cat(&[&expand(mv)?, &v], 1)?;
            if let Some(mk) = mask.take() {
                let ones = Tensor::ones((b, m), mk.dtype(), mk.device())?;
                mask = Some(Tensor::cat(&[&ones, &mk], 1)?);
            }
        }
        let q = (split_heads(&qkv[0], self.heads)? * self.scale)?;
        let (k, v) = (split_heads(&k, self.heads)?, split_heads(&v, self.heads)?);

        let mut attn = mm(&q, &k.t()?)?.relu()?;
        if self.relu_squared {
            attn = attn.sqr()?;
        }
        if let Some(mask) = &mask {
            let j = mask.dim(1)?;
            attn = masked_fill(&attn, &mask.eq(0u8)?.reshape((b, 1, 1, j))?, 0.0)?;
        }
        if self.causal {
            let (i, j) = (attn.dim(2)?, attn.dim(3)?);
            attn = masked_fill(&attn, &causal_mask(i, j, x.device())?, 0.0)?;
        }
        let out = self.norm_values.forward(&mm(&attn, &v)?)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
