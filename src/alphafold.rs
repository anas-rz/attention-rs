//! AlphaFold2 pair / MSA attention (Jumper et al., "Highly accurate protein structure prediction with
//! AlphaFold"), following lucidrains' `alphafold2-pytorch`:
//!
//! * [`AxialAttention`]: gated multi-head attention along the rows or the columns of a 2-D
//!   representation `(b, h, w, dim)`, optionally biased per head by a projection of an edge tensor.
//!   With the pair representation as edges, row / column attention is the "triangle attention
//!   around the starting / ending node"; `global_query_attn` gives the MSA column global attention
//!   (queries averaged over the other axis).
//! * [`TriangleMultiplicativeModule`]: the "outgoing" / "ingoing" triangle multiplicative update.
//!
//! As in the PyTorch modules: LayerNorm before attention (edges are used unnormalised), sigmoid gating
//! of the attention output (`gating`, initialised to weight 0 / bias 1), and a mask that hides masked
//! queries and keys alike.

use candle_core::{D, Result, Tensor};
use candle_nn::{LayerNorm, Linear, Module, VarBuilder, layer_norm, linear, linear_no_bias};

use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, split_heads};

/// lucidrains' gated `Attention` over `(B, n, dim)`.
#[derive(Debug, Clone)]
struct GatedAttention {
    heads: usize,
    scale: f64,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
    gating: Linear,
}

impl GatedAttention {
    fn new(dim: usize, heads: usize, dim_head: usize, vb: VarBuilder) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            to_q: linear_no_bias(dim, inner, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, inner * 2, vb.pp("to_kv"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
            gating: linear(dim, inner, vb.pp("gating"))?,
        })
    }

    /// `x`: `(B, n, dim)`; `mask`: `(B, n)` keep-mask (f32) hiding queries and keys; `bias`:
    /// `(B, heads, n, n)`; `tie_dim`: average queries over groups of `tie_dim` consecutive batch rows.
    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        bias: Option<&Tensor>,
        tie_dim: Option<usize>,
    ) -> Result<Tensor> {
        let (bsz, n, _) = x.dims3()?;
        let h = self.heads;
        let q = (split_heads(&self.to_q.forward(x)?, h)? * self.scale)?;
        let kv = self.to_kv.forward(x)?.chunk(2, D::Minus1)?;
        let (k, v) = (split_heads(&kv[0], h)?, split_heads(&kv[1], h)?);
        let mut dots = match tie_dim {
            Some(r) => {
                let d = q.dim(3)?;
                let qm = q.reshape((bsz / r, r, h, n, d))?.mean(1)?; // (B/r, h, n, d)
                let qm = qm
                    .unsqueeze(1)?
                    .broadcast_as((bsz / r, r, h, n, d))?
                    .reshape((bsz, h, n, d))?;
                mm(&qm, &k.t()?)?
            }
            None => mm(&q, &k.t()?)?,
        };
        if let Some(b) = bias {
            dots = dots.broadcast_add(b)?;
        }
        if let Some(m) = mask {
            let keep = m
                .reshape((bsz, 1, n, 1))?
                .broadcast_mul(&m.reshape((bsz, 1, 1, n))?)?;
            dots = masked_fill(&dots, &keep.eq(0f64)?, MASK_VALUE)?;
        }
        let attn = candle_nn::ops::softmax_last_dim(&dots.contiguous()?)?;
        let out = merge_heads(&mm(&attn, &v)?)?;
        let gates = candle_nn::ops::sigmoid(&self.gating.forward(x)?)?;
        self.to_out.forward(&out.mul(&gates)?)
    }
}

#[derive(Debug, Clone)]
pub struct AxialAttention {
    row_attn: bool,
    global_query_attn: bool,
    norm: LayerNorm,
    attn: GatedAttention,
    edges_to_attn_bias: Option<Linear>,
}

impl AxialAttention {
    /// `row_attn`: attend along `w` within each row (else along `h` within each column).
    /// `accept_edges`: add a per-head bias projected from the edges. lucidrains default `dim_head = 64`.
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        row_attn: bool,
        accept_edges: bool,
        global_query_attn: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            row_attn,
            global_query_attn,
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            attn: GatedAttention::new(dim, heads, dim_head, vb.pp("attn"))?,
            edges_to_attn_bias: accept_edges
                .then(|| linear_no_bias(dim, heads, vb.pp("edges_to_attn_bias").pp("0")))
                .transpose()?,
        })
    }

    /// `x`: `(b, h, w, dim)`; `edges`: `(b, n, n, dim)` with `n` the attended axis length (the pair
    /// representation); `mask`: `(b, h, w)` keep-mask.
    pub fn forward(
        &self,
        x: &Tensor,
        edges: Option<&Tensor>,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, h, w, d) = x.dims4()?;
        let x = self.norm.forward(x)?;
        // Fold the other axis into the batch.
        let (x, axial) = if self.row_attn {
            (x.reshape((b * h, w, d))?, h)
        } else {
            (x.transpose(1, 2)?.contiguous()?.reshape((b * w, h, d))?, w)
        };
        let mask = mask
            .map(|m| -> Result<Tensor> {
                let m = m.to_dtype(candle_core::DType::F32)?;
                if self.row_attn {
                    m.reshape((b * h, w))
                } else {
                    m.transpose(1, 2)?.contiguous()?.reshape((b * w, h))
                }
            })
            .transpose()?;
        let bias = match (&self.edges_to_attn_bias, edges) {
            (Some(proj), Some(e)) => {
                let bias = proj.forward(e)?.permute((0, 3, 1, 2))?; // (b, heads, i, j)
                let (_, hh, i, j) = bias.dims4()?;
                Some(
                    bias.unsqueeze(1)?
                        .broadcast_as((b, axial, hh, i, j))?
                        .reshape((b * axial, hh, i, j))?,
                )
            }
            _ => None,
        };
        let tie = self.global_query_attn.then_some(axial);
        let out = self.attn.forward(&x, mask.as_ref(), bias.as_ref(), tie)?;
        if self.row_attn {
            out.reshape((b, h, w, d))
        } else {
            out.reshape((b, w, h, d))?.transpose(1, 2)?.contiguous()
        }
    }
}

/// Triangle multiplicative update over a square pair representation `(b, n, n, dim)`.
#[derive(Debug, Clone)]
pub struct TriangleMultiplicativeModule {
    outgoing: bool,
    norm: LayerNorm,
    left_proj: Linear,
    right_proj: Linear,
    left_gate: Linear,
    right_gate: Linear,
    out_gate: Linear,
    to_out_norm: LayerNorm,
    to_out: Linear,
}

impl TriangleMultiplicativeModule {
    /// `outgoing`: `out[i, j] = Σ_k left[i, k] · right[j, k]`; else ingoing:
    /// `out[i, j] = Σ_k left[k, j] · right[k, i]`. `hidden_dim` defaults to `dim` upstream.
    pub fn new(dim: usize, hidden_dim: usize, outgoing: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            outgoing,
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            left_proj: linear(dim, hidden_dim, vb.pp("left_proj"))?,
            right_proj: linear(dim, hidden_dim, vb.pp("right_proj"))?,
            left_gate: linear(dim, hidden_dim, vb.pp("left_gate"))?,
            right_gate: linear(dim, hidden_dim, vb.pp("right_gate"))?,
            out_gate: linear(dim, hidden_dim, vb.pp("out_gate"))?,
            to_out_norm: layer_norm(hidden_dim, 1e-5, vb.pp("to_out_norm"))?,
            to_out: linear(hidden_dim, dim, vb.pp("to_out"))?,
        })
    }

    /// `x`: `(b, n, n, dim)`; `mask`: optional `(b, n, n)` keep-mask applied to the projections.
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (_, n, n2, _) = x.dims4()?;
        if n != n2 {
            candle_core::bail!("feature map must be square, got {n} x {n2}");
        }
        let x = self.norm.forward(x)?;
        let sig = |l: &Linear| candle_nn::ops::sigmoid(&l.forward(&x)?);
        let (mut left, mut right) = (self.left_proj.forward(&x)?, self.right_proj.forward(&x)?);
        if let Some(m) = mask {
            let m = m.to_dtype(x.dtype())?.unsqueeze(3)?;
            left = left.broadcast_mul(&m)?;
            right = right.broadcast_mul(&m)?;
        }
        let left = left
            .mul(&sig(&self.left_gate)?)?
            .permute((0, 3, 1, 2))?
            .contiguous()?; // (b, d, n, n)
        let right = right
            .mul(&sig(&self.right_gate)?)?
            .permute((0, 3, 1, 2))?
            .contiguous()?;
        let out = if self.outgoing {
            mm(&left, &right.t()?)?
        } else {
            mm(&right.t()?, &left)?
        };
        let out = self.to_out_norm.forward(&out.permute((0, 2, 3, 1))?)?;
        self.to_out.forward(&out.mul(&sig(&self.out_gate)?)?)
    }
}
