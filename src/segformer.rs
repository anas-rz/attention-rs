//! Efficient self-attention from Segformer (Xie et al.), following lucidrains' `segformer-pytorch`:
//! on a channels-first feature map, queries come from a 1×1 conv and keys/values from a strided
//! `r × r` conv, so attention is between `h·w` queries and `(h/r)·(w/r)` keys.

use candle_core::{D, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder, conv2d_no_bias};

use crate::utils::scaled_dot_product_attention;

#[derive(Debug, Clone)]
pub struct EfficientSelfAttention {
    heads: usize,
    to_q: Conv2d,
    to_kv: Conv2d,
    to_out: Conv2d,
}

impl EfficientSelfAttention {
    pub fn new(dim: usize, heads: usize, reduction_ratio: usize, vb: VarBuilder) -> Result<Self> {
        if heads == 0 || !dim.is_multiple_of(heads) {
            candle_core::bail!("dim ({dim}) must be divisible by heads ({heads}) > 0");
        }
        let strided = Conv2dConfig {
            stride: reduction_ratio,
            ..Default::default()
        };
        Ok(Self {
            heads,
            to_q: conv2d_no_bias(dim, dim, 1, Default::default(), vb.pp("to_q"))?,
            to_kv: conv2d_no_bias(dim, dim * 2, reduction_ratio, strided, vb.pp("to_kv"))?,
            to_out: conv2d_no_bias(dim, dim, 1, Default::default(), vb.pp("to_out"))?,
        })
    }

    /// `'b (h c) x y -> b h (x y) c'`
    fn to_heads(&self, t: &Tensor) -> Result<Tensor> {
        let (b, hc, x, y) = t.dims4()?;
        let c = hc / self.heads;
        t.reshape((b, self.heads, c, x * y))?
            .transpose(2, 3)?
            .contiguous()
    }

    /// `x`: `(b, dim, h, w)` → `(b, dim, h, w)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, dim, h, w) = x.dims4()?;
        let q = self.to_heads(&self.to_q.forward(x)?)?;
        let kv = self.to_kv.forward(x)?.chunk(2, 1)?;
        let (k, v) = (self.to_heads(&kv[0])?, self.to_heads(&kv[1])?);
        // Scale is (dim / heads)^-0.5, i.e. the default for the per-head dim.
        let out = scaled_dot_product_attention(&q, &k, &v, None, false, None, None)?; // (b, h, xy, c)
        debug_assert_eq!(out.dim(D::Minus1)?, dim / self.heads);
        let out = out.transpose(2, 3)?.contiguous()?.reshape((b, dim, h, w))?;
        self.to_out.forward(&out)
    }
}
