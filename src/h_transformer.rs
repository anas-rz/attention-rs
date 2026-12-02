//! H-Transformer-1D hierarchical attention (Zhu & Soricut, "H-Transformer-1D"), following lucidrains'
//! `h-transformer-1d` (`HAttention1D`, non-causal). The sequence is padded to a power of two and
//! coarsened into a pyramid (q, k averaged and v summed over pairs). Each level attends within
//! `block_size` blocks: the finest level on the diagonal, every level on the sibling ("off-diagonal")
//! blocks. Results are summed across levels and normalised, giving O(n) cost.
//!
//! As in the PyTorch code, each level subtracts its own row max before `exp`; levels are summed
//! without rescaling to a common max.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{MASK_VALUE, masked_fill, merge_heads, mm, split_heads};

/// One pyramid level: `(q, k, v, mask)`.
type Level = (Tensor, Tensor, Tensor, Option<Tensor>);

#[derive(Debug, Clone)]
pub struct HAttention1D {
    heads: usize,
    scale: f64,
    block_size: usize,
    eps: f64,
    to_qkv: Linear,
    to_out: Linear,
    rotary: Option<RotaryEmbedding>,
}

/// Swap neighbouring blocks: `'b (n r) z ... -> b n r z ...'`, flip `r`, merge back. `t`: `(B, nb, z, ...)`.
fn flip_every_two(t: &Tensor) -> Result<Tensor> {
    let dims = t.dims().to_vec();
    let mut paired = vec![dims[0], dims[1] / 2, 2];
    paired.extend_from_slice(&dims[2..]);
    let p = t.reshape(paired)?;
    Tensor::cat(&[&p.narrow(2, 1, 1)?, &p.narrow(2, 0, 1)?], 2)?.reshape(dims)
}

/// Masked sum/mean over adjacent pairs along dim 1. `t`: `(B, n, d)`, `mask`: `(B, n)` as f32.
fn aggregate_pairs(t: &Tensor, mask: Option<&Tensor>, average: bool) -> Result<Tensor> {
    let (bsz, n, d) = t.dims3()?;
    let pairs = t.reshape((bsz, n / 2, 2, d))?;
    match mask {
        None => {
            let s = pairs.sum(2)?;
            if average { s / 2.0 } else { Ok(s) }
        }
        Some(m) => {
            let m = m.reshape((bsz, n / 2, 2, 1))?;
            let total = m.sum(2)?; // (B, n/2, 1)
            let s = pairs.broadcast_mul(&m)?.sum(2)?;
            let s = if average {
                s.broadcast_div(&total.maximum(1.0)?)?
            } else {
                s
            };
            // Zero where both elements are masked.
            s.broadcast_mul(&total.gt(0f64)?.to_dtype(s.dtype())?)
        }
    }
}

impl HAttention1D {
    /// lucidrains default `block_size = 16`. `rotary` matches `HTransformer1D`'s optional
    /// `RotaryEmbedding(dim_head)` (interleaved, applied to q, k and v).
    pub fn new(
        dim: usize,
        heads: usize,
        dim_head: usize,
        block_size: usize,
        rotary: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner = heads * dim_head;
        Ok(Self {
            heads,
            scale: (dim_head as f64).powf(-0.5),
            block_size,
            eps: 1e-8,
            to_qkv: linear_no_bias(dim, inner * 3, vb.pp("to_qkv"))?,
            to_out: linear(inner, dim, vb.pp("to_out"))?,
            rotary: rotary
                .then(|| {
                    RotaryEmbedding::with_layout(
                        dim_head,
                        10_000.0,
                        RotaryLayout::Interleaved,
                        vb.device(),
                    )
                })
                .transpose()?,
        })
    }

    /// Unnormalised block attention: returns `(Y, A)` with `Y = Σ exp(S − max) v`, `A = Σ exp(S − max)`.
    fn y_and_a(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cond: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let mut s = mm(q, &k.t()?)?;
        if let Some(c) = cond {
            s = masked_fill(&s, c, MASK_VALUE)?;
        }
        let s = s.broadcast_sub(&s.max_keepdim(D::Minus1)?)?;
        let a = s.exp()?;
        let y = mm(&a, v)?;
        let a = a.sum(D::Minus1)?;
        let (bsz, nb, z, d) = y.dims4()?;
        Ok((y.reshape((bsz, nb * z, d))?, a.reshape((bsz, nb * z))?))
    }

    /// Repeat each row twice: `'b n ... -> b (n r) ...'`.
    fn upsample(t: &Tensor) -> Result<Tensor> {
        let mut dims = t.dims().to_vec();
        let mut expanded = dims.clone();
        expanded.insert(2, 2);
        let out = t.unsqueeze(2)?.broadcast_as(expanded)?;
        dims[1] *= 2;
        out.contiguous()?.reshape(dims)
    }
}

impl crate::SelfAttention for HAttention1D {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let (h, bsz) = (self.heads, self.block_size);
        let len = n.next_power_of_two();
        let pad = len - n;
        let x = x.pad_with_zeros(1, 0, pad)?;
        let mask = mask.map(|m| m.pad_with_zeros(1, 0, pad)).transpose()?;

        let qkv = self.to_qkv.forward(&x)?.chunk(3, D::Minus1)?;
        let mut q = (split_heads(&qkv[0], h)? * self.scale)?;
        let mut k = split_heads(&qkv[1], h)?;
        let mut v = split_heads(&qkv[2], h)?;
        if let Some(rot) = &self.rotary {
            (q, k, v) = (rot.rotate(&q, 0)?, rot.rotate(&k, 0)?, rot.rotate(&v, 0)?);
        }
        let d = q.dim(D::Minus1)?;
        let bh = b * h;
        let (q, k, v) = (
            q.reshape((bh, len, d))?,
            k.reshape((bh, len, d))?,
            v.reshape((bh, len, d))?,
        );
        let mask = mask
            .map(|m| {
                m.unsqueeze(1)?
                    .broadcast_as((b, h, len))?
                    .reshape((bh, len))?
                    .to_dtype(DType::F32)
            })
            .transpose()?;

        let ratio = len / bsz;
        if ratio < 4 {
            candle_core::bail!("padded length {len} must be at least 4 * block_size ({bsz})");
        }
        let num_levels = ratio.ilog2() as usize - 2;

        // Pyramid of (q, k, v, mask), finest first.
        let mut levels: Vec<Level> = vec![(q, k, v, mask)];
        for _ in 0..num_levels {
            let Some((q, k, v, m)) = levels.last().cloned() else {
                candle_core::bail!("h_transformer pyramid unexpectedly empty");
            };
            let nq = aggregate_pairs(&q, m.as_ref(), true)?;
            let nk = aggregate_pairs(&k, m.as_ref(), true)?;
            let nv = aggregate_pairs(&v, m.as_ref(), false)?;
            let nm = m
                .map(|m| {
                    let l = m.dim(1)?;
                    m.reshape((bh, l / 2, 2))?.max(2)
                })
                .transpose()?;
            levels.push((nq, nk, nv, nm));
        }
        // Coarsest first, then the finest level twice: off-diagonal, then diagonal.
        let mut order: Vec<(&Level, bool)> = levels.iter().rev().map(|l| (l, false)).collect();
        order.push((&levels[0], true));

        let mut y_acc: Option<Tensor> = None;
        let mut a_acc: Option<Tensor> = None;
        for ((q, k, v, m), is_diag) in order {
            let l = q.dim(1)?;
            let nb = l / bsz;
            let blocks = |t: &Tensor| t.reshape((bh, nb, bsz, d));
            let (qb, mut kb, mut vb) = (blocks(q)?, blocks(k)?, blocks(v)?);
            let cond = m
                .as_ref()
                .map(|m| -> Result<Tensor> {
                    let qm = m.reshape((bh, nb, bsz))?;
                    let km = if is_diag {
                        qm.clone()
                    } else {
                        flip_every_two(&qm)?
                    };
                    let keep = qm.unsqueeze(3)?.broadcast_mul(&km.unsqueeze(2)?)?;
                    keep.eq(0f64)
                })
                .transpose()?;
            if !is_diag {
                kb = flip_every_two(&kb)?;
                vb = flip_every_two(&vb)?;
            }
            let (y, a) = Self::y_and_a(&qb, &kb, &vb, cond.as_ref())?;
            (y_acc, a_acc) = match (y_acc, a_acc) {
                (Some(py), Some(pa)) if !is_diag => (
                    Some((Self::upsample(&py)? + y)?),
                    Some((Self::upsample(&pa)? + a)?),
                ),
                (Some(py), Some(pa)) => (Some((py + y)?), Some((pa + a)?)),
                _ => (Some(y), Some(a)),
            };
        }
        let (Some(y), Some(a)) = (y_acc, a_acc) else {
            candle_core::bail!("h_transformer produced no levels");
        };
        let out = y.broadcast_div(&(a + self.eps)?.unsqueeze(D::Minus1)?)?;
        let out = merge_heads(&out.reshape((b, h, len, d))?)?.narrow(1, 0, n)?;
        self.to_out.forward(&out)
    }
}
