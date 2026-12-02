//! Bidirectional cross-attention, following lucidrains' `bidirectional-cross-attention`: a sequence and
//! a context share one similarity matrix. Its softmax over keys updates the sequence from the context,
//! and its softmax over queries updates the context from the sequence, in a single step.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, softmax_f32, split_heads};

/// `nn.RMSNorm(dim)` with PyTorch's default `eps = None` (the dtype's machine epsilon).
#[derive(Debug, Clone)]
struct RmsNorm {
    weight: Tensor,
}

impl RmsNorm {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get_with_hints(dim, "weight", Init::Const(1.0))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let eps = f32::EPSILON as f64;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
        x.broadcast_div(&rms)?.broadcast_mul(&self.weight)
    }
}

#[derive(Debug, Clone)]
pub struct BidirectionalCrossAttention {
    heads: usize,
    scale: f64,
    norm: Option<(RmsNorm, RmsNorm)>,
    to_qk: Linear,
    context_to_qk: Linear,
    to_v: Linear,
    context_to_v: Linear,
    to_out: Linear,
    context_to_out: Linear,
    /// `(talking_heads, context_talking_heads)`, each `(heads, heads)`.
    talking_heads: Option<(Tensor, Tensor)>,
}

impl BidirectionalCrossAttention {
    /// `context_dim = None` means `dim`. lucidrains defaults: 8 heads × 64, no talking heads, no prenorm.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        context_dim: Option<usize>,
        talking_heads: bool,
        prenorm: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cdim = context_dim.unwrap_or(dim);
        let inner = heads * dim_head;
        let norm = prenorm
            .then(|| -> Result<_> {
                Ok((
                    RmsNorm::new(dim, vb.pp("norm"))?,
                    RmsNorm::new(cdim, vb.pp("context_norm"))?,
                ))
            })
            .transpose()?;
        let th = |name: &str| -> Result<Tensor> {
            vb.pp(name)
                .get_with_hints(
                    (heads, heads, 1, 1),
                    "weight",
                    candle_nn::init::DEFAULT_KAIMING_NORMAL,
                )?
                .reshape((heads, heads))
        };
        let talking_heads = talking_heads
            .then(|| -> Result<_> { Ok((th("talking_heads")?, th("context_talking_heads")?)) })
            .transpose()?;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            norm,
            to_qk: linear_no_bias(dim, inner, vb.pp("to_qk"))?,
            context_to_qk: linear_no_bias(cdim, inner, vb.pp("context_to_qk"))?,
            to_v: linear_no_bias(dim, inner, vb.pp("to_v"))?,
            context_to_v: linear_no_bias(cdim, inner, vb.pp("context_to_v"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
            context_to_out: linear(inner, cdim, vb.pp("context_to_out"))?,
            talking_heads,
        })
    }

    /// `out[:, o] = Σ_h w[o, h] · t[:, h]` (a 1×1 conv over heads).
    fn mix_heads(w: &Tensor, t: &Tensor) -> Result<Tensor> {
        let (b, h, i, j) = t.dims4()?;
        let flat = t.contiguous()?.reshape((b, h, i * j))?;
        w.broadcast_left(b)?
            .contiguous()?
            .matmul(&flat)?
            .reshape((b, h, i, j))
    }

    /// Returns `(out, context_out)`: `x` `(b, i, dim)` updated from `context`, and `context`
    /// `(b, j, context_dim)` updated from `x`. Masks are `(b, i)` / `(b, j)` keep-masks.
    pub fn forward(
        &self,
        x: &Tensor,
        context: &Tensor,
        mask: Option<&Tensor>,
        context_mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let (b, i, _) = x.dims3()?;
        let j = context.dim(1)?;
        let (x, context) = match &self.norm {
            Some((n, cn)) => (n.forward(x)?, cn.forward(context)?),
            None => (x.clone(), context.clone()),
        };
        let qk = split_heads(&self.to_qk.forward(&x)?, self.heads)?;
        let v = split_heads(&self.to_v.forward(&x)?, self.heads)?;
        let cqk = split_heads(&self.context_to_qk.forward(&context)?, self.heads)?;
        let cv = split_heads(&self.context_to_v.forward(&context)?, self.heads)?;

        let mut sim = (mm(&qk, &cqk.t()?)? * self.scale)?; // (b, h, i, j)
        if mask.is_some() || context_mask.is_some() {
            let ones = |n| Tensor::ones((b, n), DType::U8, x.device());
            let m = mask.cloned().map_or_else(|| ones(i), Ok)?;
            let cm = context_mask.cloned().map_or_else(|| ones(j), Ok)?;
            let keep = m
                .reshape((b, 1, i, 1))?
                .broadcast_mul(&cm.reshape((b, 1, 1, j))?)?;
            sim = masked_fill(&sim, &keep.eq(0u8)?, MASK_VALUE)?;
        }
        let mut attn = softmax_f32(&sim, D::Minus1)?;
        let mut context_attn = softmax_f32(&sim, D::Minus2)?;
        if let Some((th, cth)) = &self.talking_heads {
            attn = Self::mix_heads(th, &attn)?;
            context_attn = Self::mix_heads(cth, &context_attn)?;
        }
        let out = mm(&attn, &cv)?;
        let context_out = mm(&context_attn.t()?, &v)?;
        Ok((
            self.to_out.forward(&merge_heads(&out)?)?,
            self.context_to_out.forward(&merge_heads(&context_out)?)?,
        ))
    }
}
