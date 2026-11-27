//! Positional schemes used inside attention: rotary embeddings (RoFormer / `rotary-embedding-torch`)
//! and ALiBi linear biases (as in `x-transformers`' `AlibiPositionalBias`).

use candle_core::{D, DType, Device, Result, Tensor};

/// How rotary dimensions are paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotaryLayout {
    /// Pair dim `i` with `i + d/2` (GPT-NeoX, `local-attention`, `linear-attention-transformer`).
    HalfSplit,
    /// Pair dims `(2i, 2i+1)` (`x-transformers`, `rotary-embedding-torch`).
    Interleaved,
}

/// Rotary position embedding (Su et al., RoFormer).
///
/// Only the first `rot_dim` features of each head are rotated; the rest pass through
/// (partial rotary, as in GPT-J / x-transformers).
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    inv_freq: Tensor,
    rot_dim: usize,
    layout: RotaryLayout,
}

impl RotaryEmbedding {
    /// Half-split rotary over `dim` features. `dim` must be even; `theta` is usually `10_000.0`.
    pub fn new(dim: usize, theta: f64, device: &Device) -> Result<Self> {
        Self::with_layout(dim, theta, RotaryLayout::HalfSplit, device)
    }

    pub fn with_layout(
        rot_dim: usize,
        theta: f64,
        layout: RotaryLayout,
        device: &Device,
    ) -> Result<Self> {
        assert!(rot_dim.is_multiple_of(2), "rotary dim must be even");
        let inv: Vec<f32> = (0..rot_dim / 2)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / rot_dim as f64)) as f32)
            .collect();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv, rot_dim / 2, device)?,
            rot_dim,
            layout,
        })
    }

    pub fn rot_dim(&self) -> usize {
        self.rot_dim
    }

    /// `(cos, sin)`, each `(n, rot_dim)`, for positions `offset..offset + n`.
    pub fn cos_sin(&self, n: usize, offset: usize) -> Result<(Tensor, Tensor)> {
        let t = Tensor::arange(offset as u32, (offset + n) as u32, self.inv_freq.device())?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        let freqs = t.matmul(&self.inv_freq.unsqueeze(0)?)?; // (n, rot_dim / 2)
        let freqs = match self.layout {
            RotaryLayout::HalfSplit => Tensor::cat(&[&freqs, &freqs], D::Minus1)?,
            RotaryLayout::Interleaved => {
                Tensor::stack(&[&freqs, &freqs], D::Minus1)?.reshape((n, self.rot_dim))?
            }
        };
        Ok((freqs.cos()?, freqs.sin()?))
    }

    /// Rotate `x` of shape `(..., n, d)` by its sequence positions (starting at `offset`).
    pub fn rotate(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let n = x.dim(D::Minus2)?;
        let d = x.dim(D::Minus1)?;
        let (cos, sin) = self.cos_sin(n, offset)?;
        let (cos, sin) = (cos.to_dtype(x.dtype())?, sin.to_dtype(x.dtype())?);
        let (x_rot, x_pass) = if self.rot_dim < d {
            (
                x.narrow(D::Minus1, 0, self.rot_dim)?,
                Some(x.narrow(D::Minus1, self.rot_dim, d - self.rot_dim)?),
            )
        } else {
            (x.clone(), None)
        };
        let rotated = match self.layout {
            RotaryLayout::HalfSplit => rotate_half(&x_rot)?,
            RotaryLayout::Interleaved => rotate_half_interleaved(&x_rot)?,
        };
        let out = (x_rot.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?;
        match x_pass {
            Some(rest) => Tensor::cat(&[&out, &rest], D::Minus1),
            None => Ok(out),
        }
    }
}

/// `[x1, x2] -> [-x2, x1]` along the last dim.
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let d = x.dim(D::Minus1)?;
    let x1 = x.narrow(D::Minus1, 0, d / 2)?;
    let x2 = x.narrow(D::Minus1, d / 2, d / 2)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

/// `(x0, x1, x2, x3, ...) -> (-x1, x0, -x3, x2, ...)` along the last dim.
pub fn rotate_half_interleaved(x: &Tensor) -> Result<Tensor> {
    let shape = x.dims().to_vec();
    let d = shape[shape.len() - 1];
    let mut paired = shape.clone();
    *paired.last_mut().unwrap() = d / 2;
    paired.push(2);
    let xp = x.contiguous()?.reshape(paired)?;
    let x1 = xp.narrow(D::Minus1, 0, 1)?;
    let x2 = xp.narrow(D::Minus1, 1, 1)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?.reshape(shape)
}

/// Per-head ALiBi slopes (Press et al.), handling non-power-of-two head counts.
pub fn alibi_slopes(heads: usize) -> Vec<f32> {
    fn pow2(n: usize) -> Vec<f32> {
        let start = 2f64.powf(-(2f64.powf(-((n as f64).log2() - 3.0))));
        (0..n).map(|i| start.powi(i as i32 + 1) as f32).collect()
    }
    if heads.is_power_of_two() {
        return pow2(heads);
    }
    let closest = heads.next_power_of_two() / 2;
    let mut slopes = pow2(closest);
    slopes.extend(
        pow2(2 * closest)
            .into_iter()
            .step_by(2)
            .take(heads - closest),
    );
    slopes
}

/// ALiBi bias of shape `(heads, i, j)`: `-slope_h * |pos_i - pos_j|` with queries right-aligned to keys.
pub fn alibi_bias(heads: usize, i: usize, j: usize, device: &Device) -> Result<Tensor> {
    let slopes = alibi_slopes(heads);
    let offset = j.saturating_sub(i) as f32;
    let data: Vec<f32> = slopes
        .iter()
        .flat_map(|&s| {
            (0..i).flat_map(move |r| (0..j).map(move |c| -s * (r as f32 + offset - c as f32).abs()))
        })
        .collect();
    Tensor::from_vec(data, (heads, i, j), device)
}
