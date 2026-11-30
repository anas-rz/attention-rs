//! AlphaFold2 pair / MSA attention (Jumper et al., "Highly accurate protein structure prediction with
//! AlphaFold"), following lucidrains' `alphafold2-pytorch`:
//!
//! * [`AxialAttention`]: gated multi-head attention along the rows or the columns of a 2-D
//!   representation `(b, h, w, dim)`, optionally biased per head by a projection of an edge tensor.
//!   With the pair representation as edges, row / column attention is the "triangle attention
//!   around the starting / ending node"; `global_query_attn` gives the MSA column global attention
//!   (queries averaged over the other axis).
//! * [`TriangleMultiplicativeModule`]: the "outgoing" / "ingoing" triangle multiplicative update.
//! * [`OuterMean`], [`PairwiseAttentionBlock`], [`MsaAttentionBlock`], [`FeedForward`] and
//!   [`EvoformerBlock`]: the Evoformer built from them.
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

/// AlphaFold2-pytorch's GEGLU feed-forward: `LayerNorm → Linear(dim, 2·mult·dim) → x·gelu(gate) →
/// Linear(mult·dim, dim)` (its last layer starts at zero upstream).
#[derive(Debug, Clone)]
pub struct FeedForward {
    norm: LayerNorm,
    proj_in: Linear,
    proj_out: Linear,
}

impl FeedForward {
    /// lucidrains default `mult = 4`.
    pub fn new(dim: usize, mult: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            proj_in: linear(dim, dim * mult * 2, vb.pp("net").pp("0"))?,
            proj_out: linear(dim * mult, dim, vb.pp("net").pp("3"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self
            .proj_in
            .forward(&self.norm.forward(x)?)?
            .chunk(2, D::Minus1)?;
        self.proj_out.forward(&h[0].mul(&h[1].gelu_erf()?)?)
    }
}

/// Outer-product mean: the MSA `(b, m, n, dim)` updates the pair representation `(b, n, n, dim)`.
#[derive(Debug, Clone)]
pub struct OuterMean {
    eps: f64,
    norm: LayerNorm,
    left_proj: Linear,
    right_proj: Linear,
    proj_out: Linear,
}

impl OuterMean {
    /// `hidden_dim` defaults to `dim` upstream.
    pub fn new(dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            eps: 1e-5,
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            left_proj: linear(dim, hidden_dim, vb.pp("left_proj"))?,
            right_proj: linear(dim, hidden_dim, vb.pp("right_proj"))?,
            proj_out: linear(hidden_dim, dim, vb.pp("proj_out"))?,
        })
    }

    /// `msa`: `(b, m, n, dim)`; `mask`: optional `(b, m, n)` keep-mask. With a mask, PyTorch takes the
    /// mean over the `m` rows *and then* divides by the masked count (so it divides twice); this
    /// reproduces it.
    pub fn forward(&self, msa: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let x = self.norm.forward(msa)?;
        let left = self.left_proj.forward(&x)?;
        let right = self.right_proj.forward(&x)?;
        // outer[b, m, i, j, d] = left[b, m, i, d] * right[b, m, j, d]
        let outer = left.unsqueeze(3)?.broadcast_mul(&right.unsqueeze(2)?)?; // (b, m, n, n, hd)
        let outer = match mask {
            Some(mk) => {
                let mk = mk.to_dtype(x.dtype())?;
                let pair = mk
                    .unsqueeze(3)?
                    .broadcast_mul(&mk.unsqueeze(2)?)?
                    .unsqueeze(4)?; // (b, m, n, n, 1)
                let mean = outer.broadcast_mul(&pair)?.mean(1)?;
                mean.broadcast_div(&(pair.sum(1)? + self.eps)?)?
            }
            None => outer.mean(1)?,
        };
        self.proj_out.forward(&outer)
    }
}

/// Pair stack of an Evoformer block: optional outer-product mean from the MSA, then triangle
/// multiplication (outgoing, ingoing) and triangle attention (starting node = rows, ending node =
/// columns), each residual.
#[derive(Debug, Clone)]
pub struct PairwiseAttentionBlock {
    outer_mean: OuterMean,
    triangle_attention_outgoing: AxialAttention,
    triangle_attention_ingoing: AxialAttention,
    triangle_multiply_outgoing: TriangleMultiplicativeModule,
    triangle_multiply_ingoing: TriangleMultiplicativeModule,
}

impl PairwiseAttentionBlock {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        global_column_attn: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            outer_mean: OuterMean::new(dim, dim, vb.pp("outer_mean"))?,
            triangle_attention_outgoing: AxialAttention::new(
                dim,
                heads,
                dim_head,
                true,
                true,
                false,
                vb.pp("triangle_attention_outgoing"),
            )?,
            triangle_attention_ingoing: AxialAttention::new(
                dim,
                heads,
                dim_head,
                false,
                true,
                global_column_attn,
                vb.pp("triangle_attention_ingoing"),
            )?,
            triangle_multiply_outgoing: TriangleMultiplicativeModule::new(
                dim,
                dim,
                true,
                vb.pp("triangle_multiply_outgoing"),
            )?,
            triangle_multiply_ingoing: TriangleMultiplicativeModule::new(
                dim,
                dim,
                false,
                vb.pp("triangle_multiply_ingoing"),
            )?,
        })
    }

    /// `x`: pair `(b, n, n, dim)`; `mask`: `(b, n, n)`; `msa`/`msa_mask`: `(b, m, n, dim)` / `(b, m, n)`.
    pub fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        msa: Option<&Tensor>,
        msa_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut x = x.clone();
        if let Some(m) = msa {
            x = (&x + self.outer_mean.forward(m, msa_mask)?)?;
        }
        x = (self.triangle_multiply_outgoing.forward(&x, mask)? + &x)?;
        x = (self.triangle_multiply_ingoing.forward(&x, mask)? + &x)?;
        x = (self
            .triangle_attention_outgoing
            .forward(&x, Some(&x), mask)?
            + &x)?;
        x = (self
            .triangle_attention_ingoing
            .forward(&x, Some(&x), mask)?
            + &x)?;
        Ok(x)
    }
}

/// MSA stack of an Evoformer block: row attention biased by the pair representation, then column
/// attention, each residual.
#[derive(Debug, Clone)]
pub struct MsaAttentionBlock {
    row_attn: AxialAttention,
    col_attn: AxialAttention,
}

impl MsaAttentionBlock {
    pub fn new(dim: usize, heads: usize, dim_head: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            row_attn: AxialAttention::new(
                dim,
                heads,
                dim_head,
                true,
                true,
                false,
                vb.pp("row_attn"),
            )?,
            col_attn: AxialAttention::new(
                dim,
                heads,
                dim_head,
                false,
                false,
                false,
                vb.pp("col_attn"),
            )?,
        })
    }

    /// `x`: MSA `(b, m, n, dim)`; `mask`: `(b, m, n)`; `pairwise`: `(b, n, n, dim)`.
    pub fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        pairwise: Option<&Tensor>,
    ) -> Result<Tensor> {
        let x = (self.row_attn.forward(x, pairwise, mask)? + x)?;
        self.col_attn.forward(&x, None, mask)? + &x
    }
}

/// One Evoformer block (`EvoformerBlock`): MSA stack + transition, then pair stack + transition.
#[derive(Debug, Clone)]
pub struct EvoformerBlock {
    pair: PairwiseAttentionBlock,
    pair_ff: FeedForward,
    msa: MsaAttentionBlock,
    msa_ff: FeedForward,
}

impl EvoformerBlock {
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        global_column_attn: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let l = vb.pp("layer");
        Ok(Self {
            pair: PairwiseAttentionBlock::new(dim, heads, dim_head, global_column_attn, l.pp("0"))?,
            pair_ff: FeedForward::new(dim, 4, l.pp("1"))?,
            msa: MsaAttentionBlock::new(dim, heads, dim_head, l.pp("2"))?,
            msa_ff: FeedForward::new(dim, 4, l.pp("3"))?,
        })
    }

    /// `x`: pair `(b, n, n, dim)`, `m`: MSA `(b, rows, n, dim)`, with optional masks. Returns `(x, m)`.
    pub fn forward(
        &self,
        x: &Tensor,
        m: &Tensor,
        mask: Option<&Tensor>,
        msa_mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let m = self.msa.forward(m, msa_mask, Some(x))?;
        let m = (self.msa_ff.forward(&m)? + &m)?;
        let x = self.pair.forward(x, mask, Some(&m), msa_mask)?;
        let x = (self.pair_ff.forward(&x)? + &x)?;
        Ok((x, m))
    }
}
