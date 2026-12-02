//! MMDiT Joint Multimodal Attention (Esser et al., 2024, "Scaling Rectified Flow Transformers
//! for High-Resolution Image Synthesis" — SD3 / Flux architecture).
//!
//! Two separate modality streams (e.g. text `stream_a` and image patches `stream_b`) have their
//! own Q/K/V projections, optional per-stream QK-RMSNorm, and optional 2D rotary embeddings on
//! the spatial stream (`stream_b`). Their projected `(Q, K, V)` are concatenated along the
//! sequence axis for a single joint bidirectional attention pass, then split back and projected
//! through separate modality output layers.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear_no_bias};

use crate::positional::{RotaryEmbedding2D, RotaryLayout};
use crate::utils::{merge_heads, scaled_dot_product_attention, split_heads};

/// Configuration for [`MmDitAttention`].
#[derive(Debug, Clone)]
pub struct MmDitConfig {
    /// Feature dimension of modality A (e.g. text tokens).
    pub dim_a: usize,
    /// Feature dimension of modality B (e.g. image patches).
    pub dim_b: usize,
    pub heads: usize,
    pub dim_head: usize,
    /// Apply per-head RMSNorm to Q and K of both streams (SD3 / Flux default: `true`).
    pub qk_norm: bool,
    /// Optional 2D RoPE dimension applied to `stream_b` queries & keys (must be divisible by 4).
    pub rotary_2d_dim: Option<usize>,
    pub rotary_theta: f64,
    pub rotary_layout: RotaryLayout,
    pub norm_eps: f64,
}

impl MmDitConfig {
    pub fn new(dim_a: usize, dim_b: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim_a,
            dim_b,
            heads,
            dim_head,
            qk_norm: true,
            rotary_2d_dim: None,
            rotary_theta: 10_000.0,
            rotary_layout: RotaryLayout::HalfSplit,
            norm_eps: 1e-6,
        }
    }

    pub fn qk_norm(mut self, on: bool) -> Self {
        self.qk_norm = on;
        self
    }

    pub fn rotary_2d_dim(mut self, rot_dim: usize) -> Self {
        self.rotary_2d_dim = Some(rot_dim);
        self
    }

    pub fn rotary_theta(mut self, theta: f64) -> Self {
        self.rotary_theta = theta;
        self
    }

    pub fn rotary_layout(mut self, layout: RotaryLayout) -> Self {
        self.rotary_layout = layout;
        self
    }
}

fn head_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let orig = x.dtype();
    let upcast = matches!(orig, DType::F16 | DType::BF16);
    let xf = if upcast {
        x.to_dtype(DType::F32)?
    } else {
        x.clone()
    };
    let rms = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    let normed = xf.broadcast_div(&rms)?;
    let normed = if upcast {
        normed.to_dtype(orig)?
    } else {
        normed
    };
    normed.broadcast_mul(weight)
}

/// Dual-stream joint multimodal attention block (SD3 / Flux MMDiT).
#[derive(Debug, Clone)]
pub struct MmDitAttention {
    cfg: MmDitConfig,
    a_to_qkv: Linear,
    b_to_qkv: Linear,
    a_to_out: Linear,
    b_to_out: Linear,
    qk_norms: Option<(Tensor, Tensor, Tensor, Tensor)>, // (qa, ka, qb, kb)
    rotary_2d: Option<RotaryEmbedding2D>,
}

impl MmDitAttention {
    pub fn new(cfg: MmDitConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.heads == 0 || cfg.dim_head == 0 {
            candle_core::bail!("MmDitAttention heads and dim_head must be > 0");
        }
        let inner = cfg.heads * cfg.dim_head;
        let qk_norms = if cfg.qk_norm {
            let dh = cfg.dim_head;
            Some((
                vb.pp("norm_qa")
                    .get_with_hints(dh, "weight", Init::Const(1.0))?,
                vb.pp("norm_ka")
                    .get_with_hints(dh, "weight", Init::Const(1.0))?,
                vb.pp("norm_qb")
                    .get_with_hints(dh, "weight", Init::Const(1.0))?,
                vb.pp("norm_kb")
                    .get_with_hints(dh, "weight", Init::Const(1.0))?,
            ))
        } else {
            None
        };
        let rotary_2d = cfg
            .rotary_2d_dim
            .map(|r| {
                if r > cfg.dim_head {
                    candle_core::bail!("rotary_2d_dim ({r}) exceeds dim_head ({})", cfg.dim_head);
                }
                RotaryEmbedding2D::new(r, cfg.rotary_theta, cfg.rotary_layout, vb.device())
            })
            .transpose()?;
        Ok(Self {
            a_to_qkv: linear_no_bias(cfg.dim_a, inner * 3, vb.pp("a_to_qkv"))?,
            b_to_qkv: linear_no_bias(cfg.dim_b, inner * 3, vb.pp("b_to_qkv"))?,
            a_to_out: linear_no_bias(inner, cfg.dim_a, vb.pp("a_to_out"))?,
            b_to_out: linear_no_bias(inner, cfg.dim_b, vb.pp("b_to_out"))?,
            qk_norms,
            rotary_2d,
            cfg,
        })
    }

    /// Joint bidirectional attention across `stream_a: (b, n_a, dim_a)` and
    /// `stream_b: (b, n_b, dim_b)`.
    ///
    /// * `mask_a`, `mask_b`: optional `(b, n_a)` / `(b, n_b)` `u8` keep-masks (`1 = keep`).
    /// * `grid_b`: `(height, width)` grid for 2D RoPE on `stream_b` (required when
    ///   `rotary_2d_dim` is set).
    ///
    /// Returns `(out_a, out_b)` with the same shapes as `(stream_a, stream_b)`.
    pub fn forward(
        &self,
        stream_a: &Tensor,
        stream_b: &Tensor,
        mask_a: Option<&Tensor>,
        mask_b: Option<&Tensor>,
        grid_b: Option<(usize, usize)>,
    ) -> Result<(Tensor, Tensor)> {
        let (ba, na, _) = stream_a.dims3()?;
        let (bb, nb, _) = stream_b.dims3()?;
        if ba != bb {
            candle_core::bail!("MmDitAttention batch mismatch: stream_a={ba} vs stream_b={bb}");
        }
        let h = self.cfg.heads;

        let qkv_a = self.a_to_qkv.forward(stream_a)?.chunk(3, D::Minus1)?;
        let qkv_b = self.b_to_qkv.forward(stream_b)?.chunk(3, D::Minus1)?;
        let (mut qa, mut ka, va) = (
            split_heads(&qkv_a[0], h)?,
            split_heads(&qkv_a[1], h)?,
            split_heads(&qkv_a[2], h)?,
        );
        let (mut qb, mut kb, vb) = (
            split_heads(&qkv_b[0], h)?,
            split_heads(&qkv_b[1], h)?,
            split_heads(&qkv_b[2], h)?,
        );

        if let Some((wqa, wka, wqb, wkb)) = &self.qk_norms {
            qa = head_rms_norm(&qa, wqa, self.cfg.norm_eps)?;
            ka = head_rms_norm(&ka, wka, self.cfg.norm_eps)?;
            qb = head_rms_norm(&qb, wqb, self.cfg.norm_eps)?;
            kb = head_rms_norm(&kb, wkb, self.cfg.norm_eps)?;
        }

        if let Some(rot) = &self.rotary_2d {
            let Some((gh, gw)) = grid_b else {
                candle_core::bail!(
                    "MmDitAttention with rotary_2d_dim requires grid_b = Some((h, w))"
                );
            };
            qb = rot.rotate_2d(&qb, gh, gw)?;
            kb = rot.rotate_2d(&kb, gh, gw)?;
        }

        let q = Tensor::cat(&[&qa, &qb], 2)?;
        let k = Tensor::cat(&[&ka, &kb], 2)?;
        let v = Tensor::cat(&[&va, &vb], 2)?;

        let joint_mask = match (mask_a, mask_b) {
            (Some(ma), Some(mb)) => Some(Tensor::cat(&[ma, mb], 1)?),
            (Some(ma), None) => {
                let ones = Tensor::ones((ba, nb), DType::U8, stream_a.device())?;
                Some(Tensor::cat(&[ma, &ones], 1)?)
            }
            (None, Some(mb)) => {
                let ones = Tensor::ones((ba, na), DType::U8, stream_a.device())?;
                Some(Tensor::cat(&[&ones, mb], 1)?)
            }
            (None, None) => None,
        };

        let out = scaled_dot_product_attention(&q, &k, &v, joint_mask.as_ref(), false, None, None)?;
        let out_a = self
            .a_to_out
            .forward(&merge_heads(&out.narrow(2, 0, na)?)?)?;
        let out_b = self
            .b_to_out
            .forward(&merge_heads(&out.narrow(2, na, nb)?)?)?;
        let out_a = match mask_a {
            Some(m) => out_a.broadcast_mul(&m.to_dtype(out_a.dtype())?.reshape((ba, na, 1))?)?,
            None => out_a,
        };
        let out_b = match mask_b {
            Some(m) => out_b.broadcast_mul(&m.to_dtype(out_b.dtype())?.reshape((ba, nb, 1))?)?,
            None => out_b,
        };
        Ok((out_a, out_b))
    }
}
