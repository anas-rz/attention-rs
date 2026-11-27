//! Divided space-time attention from TimeSformer (Bertasius et al.), following lucidrains'
//! `TimeSformer-pytorch`. The input is a CLS token followed by `frames × patches` tokens
//! (frame-major). The CLS token attends to every token; each patch token attends to the CLS token
//! plus either the same patch in every frame (time) or every patch in the same frame (space).
//!
//! Rotary embeddings and frame masks of the full `TimeSformer` model are not ported.

use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{merge_heads, scaled_dot_product_attention, split_heads};

/// Which axis a [`DividedSpaceTimeAttention`] call attends along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DividedAxis {
    /// `'b (f n) d -> (b n) f d'`: each patch across frames.
    Time,
    /// `'b (f n) d -> (b f) n d'`: each frame across patches.
    Space,
}

#[derive(Debug, Clone)]
pub struct DividedSpaceTimeAttention {
    heads: usize,
    scale: f64,
    to_qkv: Linear,
    to_out: Linear,
}

impl DividedSpaceTimeAttention {
    pub fn new(dim: usize, heads: usize, dim_head: usize, vb: VarBuilder) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            // `nn.Sequential(nn.Linear(inner, dim), nn.Dropout)` in PyTorch.
            to_out: linear(inner, dim, vb.pp("to_out").pp("0"))?,
        })
    }

    /// `x`: `(b, 1 + frames * patches, dim)` with the CLS token first.
    pub fn forward(&self, x: &Tensor, frames: usize, axis: DividedAxis) -> Result<Tensor> {
        let (_, len, _) = x.dims3()?;
        if len == 0 || !(len - 1).is_multiple_of(frames) {
            candle_core::bail!("sequence length {len} is not 1 + frames ({frames}) * patches");
        }
        let patches = (len - 1) / frames;
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let q = (split_heads(&qkv[0], self.heads)? * self.scale)?;
        let k = split_heads(&qkv[1], self.heads)?;
        let v = split_heads(&qkv[2], self.heads)?;
        let (b, h, _, d) = q.dims4()?;
        let one = Some(1.0); // q is already scaled

        // CLS attends to all tokens.
        let cls_out =
            scaled_dot_product_attention(&q.narrow(2, 0, 1)?, &k, &v, None, false, None, one)?;

        // Group patch tokens: (b, h, f, n, d) → (b·h·groups, group_len, d).
        let (groups, glen) = match axis {
            DividedAxis::Time => (patches, frames),
            DividedAxis::Space => (frames, patches),
        };
        let group = |t: &Tensor| -> Result<Tensor> {
            let t = t
                .narrow(2, 1, frames * patches)?
                .reshape((b, h, frames, patches, d))?;
            let t = match axis {
                DividedAxis::Time => t.permute((0, 1, 3, 2, 4))?,
                DividedAxis::Space => t,
            };
            t.contiguous()?.reshape((b * h * groups, glen, d))
        };
        let cls_kv = |t: &Tensor| -> Result<Tensor> {
            t.narrow(2, 0, 1)?
                .unsqueeze(2)?
                .broadcast_as((b, h, groups, 1, d))?
                .contiguous()?
                .reshape((b * h * groups, 1, d))
        };
        let k_ = Tensor::cat(&[&cls_kv(&k)?, &group(&k)?], 1)?;
        let v_ = Tensor::cat(&[&cls_kv(&v)?, &group(&v)?], 1)?;
        let out = scaled_dot_product_attention(&group(&q)?, &k_, &v_, None, false, None, one)?;

        // Ungroup back to (b, h, f·n, d).
        let out = out.reshape((b, h, groups, glen, d))?;
        let out = match axis {
            DividedAxis::Time => out.permute((0, 1, 3, 2, 4))?,
            DividedAxis::Space => out,
        };
        let out = out.contiguous()?.reshape((b, h, frames * patches, d))?;
        let out = Tensor::cat(&[&cls_out, &out], 2)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
