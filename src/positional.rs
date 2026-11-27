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

/// T5 relative-position bucket, exactly as x-transformers' `RelativePositionBias._relative_position_bucket`
/// (`relative_position = k_pos - q_pos`; the log is evaluated in f32 and truncated, like PyTorch).
pub fn t5_relative_position_bucket(
    relative_position: i64,
    causal: bool,
    num_buckets: usize,
    max_distance: usize,
) -> usize {
    let mut n = -relative_position;
    let mut num_buckets = num_buckets as i64;
    let mut ret = 0i64;
    if !causal {
        num_buckets /= 2;
        if n < 0 {
            ret += num_buckets;
        }
        n = n.abs();
    } else {
        n = n.max(0);
    }
    let max_exact = num_buckets / 2;
    if n < max_exact {
        return (ret + n) as usize;
    }
    let log_ratio =
        (n as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln();
    let large = max_exact + (log_ratio * (num_buckets - max_exact) as f32) as i64;
    (ret + large.min(num_buckets - 1)) as usize
}

/// T5-style bucketed relative position bias (Raffel et al.), x-transformers' `RelativePositionBias`.
///
/// Parameter: `relative_attention_bias.weight` `(num_buckets, heads)`. The bias is multiplied by
/// `scale` (x-transformers uses `dim_head^0.5`, because it is added after the logits are scaled).
#[derive(Debug, Clone)]
pub struct RelativePositionBias {
    embedding: Tensor,
    scale: f64,
    causal: bool,
    num_buckets: usize,
    max_distance: usize,
}

impl RelativePositionBias {
    pub fn new(
        heads: usize,
        num_buckets: usize,
        max_distance: usize,
        causal: bool,
        scale: f64,
        vb: candle_nn::VarBuilder,
    ) -> Result<Self> {
        let embedding = vb.pp("relative_attention_bias").get_with_hints(
            (num_buckets, heads),
            "weight",
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            },
        )?;
        Ok(Self {
            embedding,
            scale,
            causal,
            num_buckets,
            max_distance,
        })
    }

    /// `(heads, i, j)` bias with queries right-aligned to keys.
    pub fn forward(&self, i: usize, j: usize) -> Result<Tensor> {
        let offset = j as i64 - i as i64;
        let buckets: Vec<u32> = (0..i as i64)
            .flat_map(|r| {
                (0..j as i64).map(move |c| {
                    t5_relative_position_bucket(
                        c - (r + offset),
                        self.causal,
                        self.num_buckets,
                        self.max_distance,
                    ) as u32
                })
            })
            .collect();
        let idx = Tensor::from_vec(buckets, i * j, self.embedding.device())?;
        let heads = self.embedding.dim(1)?;
        let values = self
            .embedding
            .index_select(&idx, 0)?
            .reshape((i, j, heads))?;
        values.permute((2, 0, 1))?.contiguous()? * self.scale
    }
}

/// Normalisation inside a [`DynamicPositionBias`] MLP layer.
#[derive(Debug, Clone)]
enum DpbNorm {
    /// x-transformers' bias-less `LayerNorm` (`gamma` only), used in the first layer.
    Gamma(Tensor),
    /// `nn.LayerNorm` (`weight`, `bias`), used in the later layers.
    Affine(Tensor, Tensor),
}

impl DpbNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let xc = x.broadcast_sub(&mean)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = xc.broadcast_div(&(var + 1e-5)?.sqrt()?)?;
        match self {
            Self::Gamma(g) => normed.broadcast_mul(g),
            Self::Affine(w, b) => normed.broadcast_mul(w)?.broadcast_add(b),
        }
    }
}

/// Dynamic position bias (x-transformers' `DynamicPositionBias`, from SwinV2 / CrossFormer): an MLP maps
/// each relative distance (optionally log-scaled) to a per-head bias.
///
/// Parameters: `mlp.{k}.0.{weight,bias}` (Linear), `mlp.0.1.gamma` / `mlp.{k}.1.{weight,bias}` (norms,
/// when `norm`), and `mlp.{depth}.{weight,bias}` (output Linear).
#[derive(Debug, Clone)]
pub struct DynamicPositionBias {
    layers: Vec<(candle_nn::Linear, Option<DpbNorm>)>,
    out: candle_nn::Linear,
    log_distance: bool,
}

impl DynamicPositionBias {
    pub fn new(
        dim: usize,
        heads: usize,
        depth: usize,
        log_distance: bool,
        norm: bool,
        vb: candle_nn::VarBuilder,
    ) -> Result<Self> {
        assert!(depth >= 1, "dynamic position bias depth must be >= 1");
        let mlp = vb.pp("mlp");
        let mut layers = Vec::with_capacity(depth);
        for k in 0..depth {
            let layer = mlp.pp(k.to_string());
            let d_in = if k == 0 { 1 } else { dim };
            let linear = candle_nn::linear(d_in, dim, layer.pp("0"))?;
            let norm = if !norm {
                None
            } else if k == 0 {
                Some(DpbNorm::Gamma(layer.pp("1").get_with_hints(
                    dim,
                    "gamma",
                    candle_nn::Init::Const(1.0),
                )?))
            } else {
                let ln = layer.pp("1");
                Some(DpbNorm::Affine(
                    ln.get_with_hints(dim, "weight", candle_nn::Init::Const(1.0))?,
                    ln.get_with_hints(dim, "bias", candle_nn::Init::Const(0.0))?,
                ))
            };
            layers.push((linear, norm));
        }
        let out = candle_nn::linear(dim, heads, mlp.pp(depth.to_string()))?;
        Ok(Self {
            layers,
            out,
            log_distance,
        })
    }

    /// `(heads, i, j)` bias with queries right-aligned to keys.
    pub fn forward(&self, i: usize, j: usize) -> Result<Tensor> {
        use candle_nn::Module;
        let device = self.out.weight().device();
        // Distances -(j-1) ..= (j-1), one MLP evaluation each.
        let mut pos: Vec<f32> = (-(j as i64) + 1..j as i64).map(|p| p as f32).collect();
        if self.log_distance {
            pos.iter_mut()
                .for_each(|p| *p = p.signum() * (p.abs() + 1.0).ln());
        }
        let mut h = Tensor::from_vec(pos, (2 * j - 1, 1), device)?;
        for (linear, norm) in &self.layers {
            h = linear.forward(&h)?;
            if let Some(norm) = norm {
                h = norm.forward(&h)?;
            }
            h = candle_nn::ops::silu(&h)?;
        }
        let table = self.out.forward(&h)?; // (2j - 1, heads)
        let offset = j - i;
        let idx: Vec<u32> = (0..i)
            .flat_map(|r| (0..j).map(move |c| (r + offset + j - 1 - c) as u32))
            .collect();
        let idx = Tensor::from_vec(idx, i * j, device)?;
        let heads = table.dim(1)?;
        table
            .index_select(&idx, 0)?
            .reshape((i, j, heads))?
            .permute((2, 0, 1))?
            .contiguous()
    }
}
