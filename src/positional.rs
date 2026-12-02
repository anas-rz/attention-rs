//! Positional schemes used inside attention: rotary embeddings (RoFormer / `rotary-embedding-torch`)
//! and ALiBi linear biases (as in `x-transformers`' `AlibiPositionalBias`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use candle_core::{D, DType, Device, DeviceLocation, Result, Tensor};

/// How rotary dimensions are paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotaryLayout {
    /// Pair dim `i` with `i + d/2` (GPT-NeoX, `local-attention`, `linear-attention-transformer`).
    HalfSplit,
    /// Pair dims `(2i, 2i+1)` (`x-transformers`, `rotary-embedding-torch`).
    Interleaved,
}

/// Maximum sequence length cached inside a [`RotaryEmbedding`] instance.
const ROPE_CACHE_MAX: usize = 65_536;

/// Long-context RoPE frequency/position scaling strategy.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    /// Standard unscaled RoPE.
    #[default]
    None,
    /// Linear position interpolation (Chen et al., 2023): divides positions by `factor`.
    Linear { factor: f64 },
    /// NTK-aware base scaling: scales `theta` by `factor^(rot_dim / (rot_dim - 2))`.
    Ntk { factor: f64 },
    /// YaRN (Peng et al., 2023): wavelength ramp between linear interpolation and base frequencies,
    /// with optional attention temperature `mscale` (defaults to `0.1 * ln(factor) + 1.0`).
    Yarn {
        factor: f64,
        orig_max_pos: usize,
        beta_fast: f64,
        beta_slow: f64,
        mscale: Option<f64>,
    },
    /// Llama 3.1/3.2 smooth wavelength scaling.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        orig_max_pos: usize,
    },
}

impl RopeScaling {
    /// YaRN with standard paper defaults (`beta_fast = 32.0`, `beta_slow = 1.0`, automatic `mscale`).
    pub fn yarn(factor: f64, orig_max_pos: usize) -> Self {
        Self::Yarn {
            factor,
            orig_max_pos,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: None,
        }
    }

    /// Llama 3.1 scaling with standard defaults (`low_freq_factor = 1.0`, `high_freq_factor = 4.0`).
    pub fn llama3(factor: f64, orig_max_pos: usize) -> Self {
        Self::Llama3 {
            factor,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            orig_max_pos,
        }
    }
}

/// Rotary position embedding (Su et al., RoFormer).
///
/// Only the first `rot_dim` features of each head are rotated; the rest pass through
/// (partial rotary, as in GPT-J / x-transformers). Computed `(cos, sin)` tables are cached
/// on-device and grown lazily as longer sequences are seen.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    inv_freq: Tensor,
    rot_dim: usize,
    layout: RotaryLayout,
    pos_scale: f64,
    mscale: f64,
    cache: Arc<RwLock<Option<(Tensor, Tensor)>>>,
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
        Self::from_config(rot_dim, theta, layout, RopeScaling::None, device)
    }

    /// Build a rotary embedding with explicit base `theta`, pairing [`RotaryLayout`], and
    /// long-context [`RopeScaling`].
    pub fn from_config(
        rot_dim: usize,
        theta: f64,
        layout: RotaryLayout,
        scaling: RopeScaling,
        device: &Device,
    ) -> Result<Self> {
        if rot_dim == 0 || !rot_dim.is_multiple_of(2) {
            candle_core::bail!("rotary dim ({rot_dim}) must be a positive even integer");
        }
        if !(theta.is_finite() && theta > 0.0) {
            candle_core::bail!("rotary theta ({theta}) must be finite and > 0");
        }
        let half = rot_dim / 2;
        let base_inv = |base: f64| -> Vec<f64> {
            (0..half)
                .map(|i| 1.0 / base.powf((2 * i) as f64 / rot_dim as f64))
                .collect()
        };

        let (inv_f64, pos_scale, mscale) = match scaling {
            RopeScaling::None => (base_inv(theta), 1.0, 1.0),
            RopeScaling::Linear { factor } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    candle_core::bail!("linear RoPE scaling factor ({factor}) must be >= 1.0");
                }
                (base_inv(theta), 1.0 / factor, 1.0)
            }
            RopeScaling::Ntk { factor } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    candle_core::bail!("NTK RoPE scaling factor ({factor}) must be >= 1.0");
                }
                let scaled_theta = if rot_dim > 2 {
                    theta * factor.powf(rot_dim as f64 / (rot_dim as f64 - 2.0))
                } else {
                    theta * factor
                };
                (base_inv(scaled_theta), 1.0, 1.0)
            }
            RopeScaling::Yarn {
                factor,
                orig_max_pos,
                beta_fast,
                beta_slow,
                mscale,
            } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    candle_core::bail!("YaRN factor ({factor}) must be >= 1.0");
                }
                if orig_max_pos == 0 {
                    candle_core::bail!("YaRN orig_max_pos must be > 0");
                }
                let find_correction_dim = |num_rotations: f64| -> f64 {
                    (rot_dim as f64
                        * (orig_max_pos as f64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let low = find_correction_dim(beta_fast).floor().max(0.0);
                let high = find_correction_dim(beta_slow)
                    .ceil()
                    .min((rot_dim - 1) as f64);
                let denom = (high - low).max(1e-3);
                let freqs: Vec<f64> = base_inv(theta)
                    .into_iter()
                    .enumerate()
                    .map(|(i, inv_f)| {
                        // smooth = 1 for high-freq (extrapolate), 0 for low-freq (interpolate)
                        let ramp = ((i as f64 - low) / denom).clamp(0.0, 1.0);
                        let inv_extrap = inv_f;
                        let inv_interp = inv_f / factor;
                        inv_interp * ramp + inv_extrap * (1.0 - ramp)
                    })
                    .collect();
                let attn_scale = mscale.unwrap_or_else(|| {
                    if factor <= 1.0 {
                        1.0
                    } else {
                        0.1 * factor.ln() + 1.0
                    }
                });
                (freqs, 1.0, attn_scale)
            }
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_pos,
            } => {
                if !(factor.is_finite() && factor >= 1.0) {
                    candle_core::bail!("Llama3 RoPE factor ({factor}) must be >= 1.0");
                }
                if orig_max_pos == 0
                    || low_freq_factor <= 0.0
                    || high_freq_factor <= low_freq_factor
                {
                    candle_core::bail!(
                        "Llama3 RoPE requires orig_max_pos > 0 and 0 < low_freq_factor < high_freq_factor"
                    );
                }
                let low_wavelen = orig_max_pos as f64 / low_freq_factor;
                let high_wavelen = orig_max_pos as f64 / high_freq_factor;
                let freqs: Vec<f64> = base_inv(theta)
                    .into_iter()
                    .map(|inv_f| {
                        let wavelen = 2.0 * std::f64::consts::PI / inv_f;
                        if wavelen < high_wavelen {
                            inv_f
                        } else if wavelen > low_wavelen {
                            inv_f / factor
                        } else {
                            let smooth = (orig_max_pos as f64 / wavelen - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1.0 - smooth) * inv_f / factor + smooth * inv_f
                        }
                    })
                    .collect();
                (freqs, 1.0, 1.0)
            }
        };

        let inv: Vec<f32> = inv_f64.into_iter().map(|v| v as f32).collect();
        Ok(Self {
            inv_freq: Tensor::from_vec(inv, half, device)?,
            rot_dim,
            layout,
            pos_scale,
            mscale,
            cache: Arc::new(RwLock::new(None)),
        })
    }

    pub fn rot_dim(&self) -> usize {
        self.rot_dim
    }

    pub fn layout(&self) -> RotaryLayout {
        self.layout
    }

    pub fn mscale(&self) -> f64 {
        self.mscale
    }

    fn compute_cos_sin(&self, n: usize, offset: usize) -> Result<(Tensor, Tensor)> {
        let mut t = Tensor::arange(offset as u32, (offset + n) as u32, self.inv_freq.device())?
            .to_dtype(DType::F32)?
            .unsqueeze(1)?;
        if self.pos_scale != 1.0 {
            t = (t * self.pos_scale)?;
        }
        let freqs = t.matmul(&self.inv_freq.unsqueeze(0)?)?; // (n, rot_dim / 2)
        let freqs = match self.layout {
            RotaryLayout::HalfSplit => Tensor::cat(&[&freqs, &freqs], D::Minus1)?,
            RotaryLayout::Interleaved => {
                Tensor::stack(&[&freqs, &freqs], D::Minus1)?.reshape((n, self.rot_dim))?
            }
        };
        let (mut cos, mut sin) = (freqs.cos()?, freqs.sin()?);
        if self.mscale != 1.0 {
            cos = (cos * self.mscale)?;
            sin = (sin * self.mscale)?;
        }
        Ok((cos, sin))
    }

    /// `(cos, sin)`, each `(n, rot_dim)`, for positions `offset..offset + n`.
    pub fn cos_sin(&self, n: usize, offset: usize) -> Result<(Tensor, Tensor)> {
        if n == 0 {
            let empty = Tensor::zeros((0, self.rot_dim), DType::F32, self.inv_freq.device())?;
            return Ok((empty.clone(), empty));
        }
        let need = offset.saturating_add(n);
        if need > ROPE_CACHE_MAX {
            return self.compute_cos_sin(n, offset);
        }
        if let Ok(guard) = self.cache.read()
            && let Some((cos, sin)) = guard.as_ref()
            && cos.dim(0)? >= need
        {
            return Ok((cos.narrow(0, offset, n)?, sin.narrow(0, offset, n)?));
        }
        let cap = need.next_power_of_two().clamp(64, ROPE_CACHE_MAX);
        let (cos, sin) = self.compute_cos_sin(cap, 0)?;
        if let Ok(mut guard) = self.cache.write() {
            let replace = guard
                .as_ref()
                .and_then(|(c, _)| c.dim(0).ok())
                .is_none_or(|len| len < cap);
            if replace {
                *guard = Some((cos.clone(), sin.clone()));
            }
        }
        Ok((cos.narrow(0, offset, n)?, sin.narrow(0, offset, n)?))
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
    let Some(&d) = shape.last() else {
        candle_core::bail!("rotate_half_interleaved requires a non-scalar tensor");
    };
    if !d.is_multiple_of(2) {
        candle_core::bail!("last dim ({d}) must be even for interleaved rotary");
    }
    let mut paired = shape.clone();
    if let Some(last) = paired.last_mut() {
        *last = d / 2;
    }
    paired.push(2);
    let xp = x.contiguous()?.reshape(paired)?;
    let x1 = xp.narrow(D::Minus1, 0, 1)?;
    let x2 = xp.narrow(D::Minus1, 1, 1)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?.reshape(shape)
}

/// 2D axial rotary position embedding for vision and multimodal models (ViT, DiT, Qwen-VL).
///
/// Splits the first `rot_dim` channels (must be divisible by 4) into two halves of `rot_dim / 2`:
/// the first half encodes row (`y`) positions `0..height` and the second encodes column (`x`)
/// positions `0..width`. Remaining channels `rot_dim..d` pass through unchanged.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding2D {
    y_rope: RotaryEmbedding,
    x_rope: RotaryEmbedding,
    rot_dim: usize,
    layout: RotaryLayout,
}

impl RotaryEmbedding2D {
    pub fn new(rot_dim: usize, theta: f64, layout: RotaryLayout, device: &Device) -> Result<Self> {
        if rot_dim == 0 || !rot_dim.is_multiple_of(4) {
            candle_core::bail!("2D rotary dim ({rot_dim}) must be a positive multiple of 4");
        }
        let half = rot_dim / 2;
        Ok(Self {
            y_rope: RotaryEmbedding::with_layout(half, theta, layout, device)?,
            x_rope: RotaryEmbedding::with_layout(half, theta, layout, device)?,
            rot_dim,
            layout,
        })
    }

    pub fn rot_dim(&self) -> usize {
        self.rot_dim
    }

    /// `(cos, sin)`, each `(height * width, rot_dim)`, in row-major `(y, x)` order.
    pub fn cos_sin_2d(&self, height: usize, width: usize) -> Result<(Tensor, Tensor)> {
        let half = self.rot_dim / 2;
        let (cy, sy) = self.y_rope.cos_sin(height, 0)?; // (H, half)
        let (cx, sx) = self.x_rope.cos_sin(width, 0)?; // (W, half)
        let cy = cy
            .unsqueeze(1)?
            .broadcast_as((height, width, half))?
            .reshape((height * width, half))?;
        let sy = sy
            .unsqueeze(1)?
            .broadcast_as((height, width, half))?
            .reshape((height * width, half))?;
        let cx = cx
            .unsqueeze(0)?
            .broadcast_as((height, width, half))?
            .reshape((height * width, half))?;
        let sx = sx
            .unsqueeze(0)?
            .broadcast_as((height, width, half))?
            .reshape((height * width, half))?;
        Ok((
            Tensor::cat(&[&cy, &cx], D::Minus1)?,
            Tensor::cat(&[&sy, &sx], D::Minus1)?,
        ))
    }

    /// Rotate `x` of shape `(..., height * width, d)` by 2D grid coordinates.
    pub fn rotate_2d(&self, x: &Tensor, height: usize, width: usize) -> Result<Tensor> {
        let n = x.dim(D::Minus2)?;
        let d = x.dim(D::Minus1)?;
        if n != height * width {
            candle_core::bail!(
                "rotate_2d expected sequence length {} ({height}*{width}), got {n}",
                height * width
            );
        }
        if self.rot_dim > d {
            candle_core::bail!("2D rotary dim ({}) exceeds feature dim ({d})", self.rot_dim);
        }
        let half = self.rot_dim / 2;
        let (cos, sin) = self.cos_sin_2d(height, width)?;
        let (cos, sin) = (cos.to_dtype(x.dtype())?, sin.to_dtype(x.dtype())?);
        let xy = x.narrow(D::Minus1, 0, half)?;
        let xx = x.narrow(D::Minus1, half, half)?;
        let rotate_part = |part: &Tensor| -> Result<Tensor> {
            match self.layout {
                RotaryLayout::HalfSplit => rotate_half(part),
                RotaryLayout::Interleaved => rotate_half_interleaved(part),
            }
        };
        let rot_y = rotate_part(&xy)?;
        let rot_x = rotate_part(&xx)?;
        let x_rot = Tensor::cat(&[&xy, &xx], D::Minus1)?;
        let rotated = Tensor::cat(&[&rot_y, &rot_x], D::Minus1)?;
        let out = (x_rot.broadcast_mul(&cos)? + rotated.broadcast_mul(&sin)?)?;
        if self.rot_dim < d {
            let rest = x.narrow(D::Minus1, self.rot_dim, d - self.rot_dim)?;
            Tensor::cat(&[&out, &rest], D::Minus1)
        } else {
            Ok(out)
        }
    }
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

/// Maximum square side cached per `(device, heads)` for [`alibi_bias`].
const ALIBI_CACHE_MAX: usize = 4096;
/// Maximum number of `(device, heads)` tables kept in the ALiBi cache.
const ALIBI_CACHE_ENTRIES: usize = 16;

fn alibi_cache() -> &'static RwLock<HashMap<(DeviceLocation, usize), Tensor>> {
    static CACHE: OnceLock<RwLock<HashMap<(DeviceLocation, usize), Tensor>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn build_square_alibi(heads: usize, side: usize, device: &Device) -> Result<Tensor> {
    let slopes = alibi_slopes(heads);
    let data: Vec<f32> = slopes
        .iter()
        .flat_map(|&s| {
            (0..side).flat_map(move |r| (0..side).map(move |c| -s * (r as f32 - c as f32).abs()))
        })
        .collect();
    Tensor::from_vec(data, (heads, side, side), device)
}

/// ALiBi bias of shape `(heads, i, j)`: `-slope_h * |pos_i - pos_j|` with queries right-aligned to keys.
///
/// Backed by a bounded per-`(device, heads)` cache so repeated forward passes avoid rebuilding and
/// uploading the bias tensor.
pub fn alibi_bias(heads: usize, i: usize, j: usize, device: &Device) -> Result<Tensor> {
    let offset = j.saturating_sub(i);
    let need = i.max(j);
    if need == 0 {
        return Tensor::zeros((heads, i, j), DType::F32, device);
    }
    if need > ALIBI_CACHE_MAX {
        let slopes = alibi_slopes(heads);
        let off = offset as f32;
        let data: Vec<f32> = slopes
            .iter()
            .flat_map(|&s| {
                (0..i)
                    .flat_map(move |r| (0..j).map(move |c| -s * (r as f32 + off - c as f32).abs()))
            })
            .collect();
        return Tensor::from_vec(data, (heads, i, j), device);
    }
    let key = (device.location(), heads);
    if let Ok(guard) = alibi_cache().read()
        && let Some(cached) = guard.get(&key)
        && cached.dim(1)? >= need
    {
        return cached.narrow(1, offset, i)?.narrow(2, 0, j);
    }
    let cap = need.next_power_of_two().clamp(64, ALIBI_CACHE_MAX);
    let bias = build_square_alibi(heads, cap, device)?;
    if let Ok(mut guard) = alibi_cache().write() {
        let replace = guard
            .get(&key)
            .and_then(|existing| existing.dim(1).ok())
            .is_none_or(|dim| dim < cap);
        if replace {
            if !guard.contains_key(&key) && guard.len() >= ALIBI_CACHE_ENTRIES {
                guard.clear();
            }
            guard.insert(key, bias.clone());
        }
    }
    bias.narrow(1, offset, i)?.narrow(2, 0, j)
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
        if depth == 0 {
            candle_core::bail!("dynamic position bias depth must be >= 1");
        }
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
        let dtype = self.out.weight().dtype();
        let mut h = Tensor::from_vec(pos, (2 * j - 1, 1), device)?.to_dtype(dtype)?;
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
