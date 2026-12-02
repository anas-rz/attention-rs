//! Axial attention (Ho et al., "Axial Attention in Multidimensional Transformers"), following
//! lucidrains' `axial-attention`: full self-attention along one axis of a multi-dimensional tensor
//! at a time, with the other axes folded into the batch. The per-axis results are summed (default)
//! or applied one after another.

use candle_core::{D, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::utils::{merge_heads, scaled_dot_product_attention, split_heads};

/// The plain self-attention used along each axis (`axial_attention.SelfAttention`).
#[derive(Debug, Clone)]
struct AxisAttention {
    heads: usize,
    to_q: Linear,
    to_kv: Linear,
    to_out: Linear,
}

impl AxisAttention {
    fn new(dim: usize, heads: usize, dim_head: usize, vb: VarBuilder) -> Result<Self> {
        let hidden = heads * dim_head;
        Ok(Self {
            heads,
            to_q: linear_no_bias(dim, hidden, vb.pp("to_q"))?,
            to_kv: linear_no_bias(dim, hidden * 2, vb.pp("to_kv"))?,
            to_out: linear(hidden, dim, vb.pp("to_out"))?,
        })
    }

    /// `x`: `(batch, t, dim)`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let q = split_heads(&self.to_q.forward(x)?, self.heads)?;
        let kv = self.to_kv.forward(x)?.chunk(2, D::Minus1)?;
        let (k, v) = (
            split_heads(&kv[0], self.heads)?,
            split_heads(&kv[1], self.heads)?,
        );
        let out = scaled_dot_product_attention(&q, &k, &v, None, false, None, None)?;
        self.to_out.forward(&merge_heads(&out)?)
    }
}

#[derive(Debug, Clone)]
pub struct AxialAttention {
    /// `(permutation, inverse permutation, attention)` per axis.
    axes: Vec<(Vec<usize>, Vec<usize>, AxisAttention)>,
    total_dims: usize,
    sum_axial_out: bool,
}

impl AxialAttention {
    /// * `num_dimensions`: number of axial dims (2 for images, 3 for video)
    /// * `dim_index`: where the feature dim is, e.g. `-1` for `(b, h, w, c)` or `1` for `(b, c, h, w)`
    /// * `dim_head`: `None` means `dim / heads`
    pub fn new(
        dim: usize,
        num_dimensions: usize,
        heads: usize,
        dim_head: Option<usize>,
        dim_index: isize,
        sum_axial_out: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        if heads == 0 || !dim.is_multiple_of(heads) {
            candle_core::bail!("dim ({dim}) must be divisible by heads ({heads}) > 0");
        }
        if num_dimensions == 0 {
            candle_core::bail!("num_dimensions must be > 0");
        }
        let total = num_dimensions + 2;
        let emb = if dim_index > 0 {
            dim_index as usize
        } else {
            (dim_index + total as isize) as usize
        };
        let dim_head = dim_head.unwrap_or(dim / heads);
        let axes = (1..total)
            .filter(|&a| a != emb)
            .enumerate()
            .map(|(i, axial)| {
                // Same order as `calculate_permutations`: remaining dims ascending, then axial, then emb.
                let mut perm: Vec<usize> = (0..total).filter(|&d| d != axial && d != emb).collect();
                perm.extend([axial, emb]);
                let mut inv = vec![0; total];
                for (pos, &d) in perm.iter().enumerate() {
                    inv[d] = pos;
                }
                let attn = AxisAttention::new(
                    dim,
                    heads,
                    dim_head,
                    vb.pp("axial_attentions").pp(i.to_string()).pp("fn"),
                )?;
                Ok((perm, inv, attn))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            axes,
            total_dims: total,
            sum_axial_out,
        })
    }

    fn along_axis(
        x: &Tensor,
        perm: &[usize],
        inv: &[usize],
        attn: &AxisAttention,
    ) -> Result<Tensor> {
        let axial = x.permute(perm.to_vec())?.contiguous()?;
        let shape = axial.dims().to_vec();
        let (t, d) = (shape[shape.len() - 2], shape[shape.len() - 1]);
        let rows: usize = shape[..shape.len() - 2].iter().product();
        let out = attn.forward(&axial.reshape((rows, t, d))?)?;
        out.reshape(shape)?.permute(inv.to_vec())?.contiguous()
    }

    /// `x` has `num_dimensions + 2` dims, with the feature dim at `dim_index`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != self.total_dims {
            candle_core::bail!("expected a {}-D input, got {:?}", self.total_dims, x.dims());
        }
        if self.sum_axial_out {
            let mut total: Option<Tensor> = None;
            for (perm, inv, attn) in &self.axes {
                let y = Self::along_axis(x, perm, inv, attn)?;
                total = Some(match total {
                    Some(t) => (t + y)?,
                    None => y,
                });
            }
            total.ok_or_else(|| {
                candle_core::Error::msg("axial attention requires at least one axis")
            })
        } else {
            let mut out = x.clone();
            for (perm, inv, attn) in &self.axes {
                out = Self::along_axis(&out, perm, inv, attn)?;
            }
            Ok(out)
        }
    }
}
