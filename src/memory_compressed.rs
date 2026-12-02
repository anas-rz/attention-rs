//! Memory-compressed attention (Liu et al., "Generating Wikipedia by Summarizing Long Sequences"),
//! following lucidrains' `memory-compressed-attention`: keys and values are compressed along the
//! sequence by a strided grouped convolution (`compression_factor`), and a learned null key/value is
//! prepended so every query has something to attend to.
//!
//! Matches the PyTorch code's quirks: keys/values are zero-padded at the *front* to a multiple of the
//! compression factor, and logits are scaled by `dim^-0.5` (the model dim, not the head dim).

use candle_core::{D, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::SelfAttention;
use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, softmax_last_dim_f32, split_heads};

#[derive(Debug, Clone)]
pub struct MemoryCompressedAttention {
    heads: usize,
    causal: bool,
    compression_factor: usize,
    to_qkv: Linear,
    compress: Conv1d,
    null_k: Tensor,
    null_v: Tensor,
    to_out: Linear,
}

impl MemoryCompressedAttention {
    /// lucidrains defaults: `heads = 8`, `compression_factor = 3`.
    pub fn new(
        dim: usize,
        heads: usize,
        causal: bool,
        compression_factor: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if heads == 0 || !dim.is_multiple_of(heads) {
            candle_core::bail!("dim ({dim}) must be divisible by heads ({heads}) > 0");
        }
        if compression_factor == 0 {
            candle_core::bail!("compression_factor must be > 0");
        }
        let cfg = Conv1dConfig {
            stride: compression_factor,
            groups: heads,
            ..Default::default()
        };
        let compress = candle_nn::conv1d(
            dim,
            dim,
            compression_factor,
            cfg,
            vb.pp("compress_fn").pp("conv"),
        )?;
        let zeros = Init::Const(0.0);
        Ok(Self {
            heads,
            causal,
            compression_factor,
            to_qkv: linear_no_bias(dim, dim * 3, vb.pp("to_qkv"))?,
            compress,
            null_k: vb.get_with_hints((1, 1, dim), "null_k", zeros)?,
            null_v: vb.get_with_hints((1, 1, dim), "null_v", zeros)?,
            to_out: linear(dim, dim, vb.pp("to_out"))?,
        })
    }

    /// `(b, n, d)` → `(b, n / cf, d)` with the strided conv over the sequence.
    fn compress(&self, t: &Tensor) -> Result<Tensor> {
        self.compress
            .forward(&t.transpose(1, 2)?.contiguous()?)?
            .transpose(1, 2)
    }
}

impl SelfAttention for MemoryCompressedAttention {
    /// `mask`: `(b, n)` keep-mask. A compressed key block is attendable if any of its tokens is kept.
    /// (Deviation: the PyTorch version's mask comparison is inverted and makes valid queries attend
    /// only to the null key.)
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, d) = x.dims3()?;
        let cf = self.compression_factor;
        let qkv = self.to_qkv.forward(x)?.chunk(3, D::Minus1)?;
        let pad = (cf - t % cf) % cf;
        let (k, v) = (
            qkv[1].pad_with_zeros(1, pad, 0)?,
            qkv[2].pad_with_zeros(1, pad, 0)?,
        );
        let (k, v) = (self.compress(&k)?, self.compress(&v)?);
        let blocks = k.dim(1)?;
        let k = Tensor::cat(&[&self.null_k.broadcast_as((b, 1, d))?, &k], 1)?;
        let v = Tensor::cat(&[&self.null_v.broadcast_as((b, 1, d))?, &v], 1)?;

        let q = split_heads(&qkv[0], self.heads)?;
        let (k, v) = (split_heads(&k, self.heads)?, split_heads(&v, self.heads)?);
        let mut dots = (mm(&q, &k.t()?)? * (d as f64).powf(-0.5))?; // (b, h, t, 1 + blocks)

        if self.causal {
            // A query may see a block only if the block's last real token is not in its future.
            // Front padding means block `c` ends at original position `(c + 1) * cf - 1 - pad`.
            let data: Vec<u8> = (0..t as isize)
                .flat_map(|i| {
                    // Column 0 is the null key, which is always visible.
                    std::iter::once(0u8).chain((0..blocks).map(move |c| {
                        let last = ((c + 1) * cf - 1) as isize - pad as isize;
                        u8::from(last > i)
                    }))
                })
                .collect();
            let cond = Tensor::from_vec(data, (t, 1 + blocks), x.device())?;
            dots = masked_fill(&dots, &cond, MASK_VALUE)?;
        }
        if let Some(mask) = mask {
            let m = mask
                .to_dtype(candle_core::DType::F32)?
                .pad_with_zeros(1, pad, 0)?;
            let block_keep = m.reshape((b, blocks, cf))?.sum(2)?.gt(0f64)?; // (b, blocks)
            let keep = Tensor::cat(
                &[
                    &Tensor::ones((b, 1), block_keep.dtype(), x.device())?,
                    &block_keep,
                ],
                1,
            )?;
            let cond = keep.eq(0u8)?.reshape((b, 1, 1, 1 + blocks))?;
            dots = masked_fill(&dots, &cond, MASK_VALUE)?;
        }

        let attn = softmax_last_dim_f32(&dots)?;
        let out = mm(&attn, &v)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}
