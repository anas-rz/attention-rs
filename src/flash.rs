//! FLASH and the Gated Attention Unit (Hua et al., "Transformer Quality in Linear Time"), following
//! lucidrains' `FLASH-pytorch`.
//!
//! * [`Gau`]: a single-head, gated attention unit with squared-ReLU (or Laplace) attention over the full
//!   sequence.
//! * [`Flash`]: mixed-chunk attention: quadratic attention within groups of `group_size` tokens plus
//!   linear attention across groups (causal via an exclusive prefix sum over groups).
//!
//! Both include their input residual (`+ x`), as in the PyTorch modules.

use candle_core::{D, Device, Result, Tensor};
use candle_nn::{Init, LayerNorm, Linear, Module, VarBuilder, layer_norm, linear};

use crate::positional::{RotaryEmbedding, RotaryLayout, t5_relative_position_bucket};
use crate::utils::{causal_mask, cumsum, masked_fill, mm};

/// Normalisation applied to the input (`norm_klass` in PyTorch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashNorm {
    /// `nn.LayerNorm(dim)` (the default).
    LayerNorm,
    /// `ScaleNorm`: `x / max(‖x‖·dim^-0.5, 1e-5) · g` with a single learned `g`.
    ScaleNorm,
}

#[derive(Debug, Clone)]
enum Norm {
    Layer(LayerNorm),
    Scale { g: Tensor, scale: f64 },
}

impl Norm {
    fn new(kind: FlashNorm, dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(match kind {
            FlashNorm::LayerNorm => Self::Layer(layer_norm(dim, 1e-5, vb)?),
            FlashNorm::ScaleNorm => Self::Scale {
                g: vb.get_with_hints(1, "g", Init::Const(1.0))?,
                scale: (dim as f64).powf(-0.5),
            },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Layer(ln) => ln.forward(x),
            Self::Scale { g, scale } => {
                let norm = (x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()? * *scale)?.maximum(1e-5)?;
                x.broadcast_div(&norm)?.broadcast_mul(g)
            }
        }
    }
}

/// `relu(x)^2`, or the Laplace attention function `0.5 · (1 + erf((x − μ) / (σ√2)))`.
fn attn_fn(x: &Tensor, laplace: bool) -> Result<Tensor> {
    if !laplace {
        return x.relu()?.sqr();
    }
    let mu = 0.5f64.sqrt();
    let std = (4.0 * std::f64::consts::PI).powf(-0.5);
    ((x - mu)? / (std * 2f64.sqrt()))?.erf()?.affine(0.5, 0.5)
}

/// FLASH-pytorch's single-head `T5RelativePositionBias` (32 buckets, max distance 128), `(i, j)`.
#[derive(Debug, Clone)]
struct T5Bias {
    weight: Tensor,
    scale: f64,
    causal: bool,
}

impl T5Bias {
    fn new(scale: f64, causal: bool, vb: VarBuilder) -> Result<Self> {
        let weight = vb.pp("relative_attention_bias").get_with_hints(
            (32, 1),
            "weight",
            Init::Randn {
                mean: 0.0,
                stdev: 1.0,
            },
        )?;
        Ok(Self {
            weight,
            scale,
            causal,
        })
    }

    fn forward(&self, i: usize, j: usize, device: &Device) -> Result<Tensor> {
        let idx: Vec<u32> = (0..i as i64)
            .flat_map(|r| {
                (0..j as i64)
                    .map(move |c| t5_relative_position_bucket(c - r, self.causal, 32, 128) as u32)
            })
            .collect();
        let idx = Tensor::from_vec(idx, i * j, device)?;
        self.weight.index_select(&idx, 0)?.reshape((i, j))? * self.scale
    }
}

/// `OffsetScale`: `heads` learned (gamma, beta) pairs applied to one shared projection.
fn offset_scale(x: &Tensor, gamma: &Tensor, beta: &Tensor) -> Result<Vec<Tensor>> {
    (0..gamma.dim(0)?)
        .map(|h| {
            x.broadcast_mul(&gamma.get(h)?)?
                .broadcast_add(&beta.get(h)?)
        })
        .collect()
}

fn offset_scale_params(heads: usize, dim: usize, vb: VarBuilder) -> Result<(Tensor, Tensor)> {
    Ok((
        vb.get_with_hints(
            (heads, dim),
            "gamma",
            Init::Randn {
                mean: 0.0,
                stdev: 0.02,
            },
        )?,
        vb.get_with_hints((heads, dim), "beta", Init::Const(0.0))?,
    ))
}

/// Zero `t`: `(b, ..., j)` wherever the `(b, j)` keep-mask is 0.
fn zero_masked_keys(t: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let mut shape = vec![mask.dim(0)?];
    shape.extend(std::iter::repeat_n(1, t.rank() - 2));
    shape.push(mask.dim(1)?);
    t.broadcast_mul(&mask.to_dtype(t.dtype())?.reshape(shape)?)
}

#[derive(Debug, Clone)]
pub struct Gau {
    causal: bool,
    laplace_attn_fn: bool,
    add_residual: bool,
    norm: Norm,
    to_hidden: Linear,
    to_qk: Linear,
    gamma: Tensor,
    beta: Tensor,
    rel_pos_bias: T5Bias,
    to_out: Linear,
}

impl Gau {
    /// lucidrains defaults: `query_key_dim = 128`, `expansion_factor = 2.0`, `add_residual = true`.
    /// (The PyTorch GAU always adds its T5 bias; its `rel_pos_bias` flag is unused.)
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        query_key_dim: usize,
        expansion_factor: f64,
        add_residual: bool,
        causal: bool,
        laplace_attn_fn: bool,
        norm: FlashNorm,
        vb: VarBuilder,
    ) -> Result<Self> {
        let hidden = (expansion_factor * dim as f64) as usize;
        let (gamma, beta) = offset_scale_params(2, query_key_dim, vb.pp("offsetscale"))?;
        Ok(Self {
            causal,
            laplace_attn_fn,
            add_residual,
            norm: Norm::new(norm, dim, vb.pp("norm"))?,
            to_hidden: linear(dim, hidden * 2, vb.pp("to_hidden").pp("0"))?,
            to_qk: linear(dim, query_key_dim, vb.pp("to_qk").pp("0"))?,
            gamma,
            beta,
            rel_pos_bias: T5Bias::new((dim as f64).sqrt(), causal, vb.pp("rel_pos_bias"))?,
            to_out: linear(hidden, dim, vb.pp("to_out").pp("0"))?,
        })
    }

    /// `x`: `(b, n, dim)`; `mask`: optional `(b, n)` key keep-mask.
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let n = x.dim(1)?;
        let normed = self.norm.forward(x)?;
        let hidden =
            candle_nn::ops::silu(&self.to_hidden.forward(&normed)?)?.chunk(2, D::Minus1)?;
        let (v, gate) = (&hidden[0], &hidden[1]);
        let qk = candle_nn::ops::silu(&self.to_qk.forward(&normed)?)?;
        let qk = offset_scale(&qk, &self.gamma, &self.beta)?;
        let sim = mm(&qk[0], &qk[1].t()?)?.broadcast_add(&self.rel_pos_bias.forward(
            n,
            n,
            x.device(),
        )?)?;
        let mut attn = attn_fn(&(sim / n as f64)?, self.laplace_attn_fn)?;
        if let Some(mask) = mask {
            attn = zero_masked_keys(&attn, mask)?;
        }
        if self.causal {
            attn = masked_fill(&attn, &causal_mask(n, n, x.device())?, 0.0)?;
        }
        let out = self.to_out.forward(&mm(&attn, v)?.mul(gate)?)?;
        if self.add_residual { out + x } else { Ok(out) }
    }
}

#[derive(Debug, Clone)]
pub struct Flash {
    group_size: usize,
    causal: bool,
    shift_tokens: bool,
    laplace_attn_fn: bool,
    reduce_group_non_causal_attn: bool,
    norm: Norm,
    to_hidden: Linear,
    to_qk: Linear,
    gamma: Tensor,
    beta: Tensor,
    rel_pos_bias: T5Bias,
    rotary: Option<RotaryEmbedding>,
    to_out: Linear,
}

#[derive(Debug, Clone)]
pub struct FlashConfig {
    pub dim: usize,
    /// lucidrains default 256.
    pub group_size: usize,
    /// lucidrains default 128.
    pub query_key_dim: usize,
    /// lucidrains default 2.0.
    pub expansion_factor: f64,
    pub causal: bool,
    /// Interleaved rotary over this many q/k features (`FLASHTransformer` uses `min(32, query_key_dim)`).
    pub rotary_dim: Option<usize>,
    pub norm: FlashNorm,
    pub shift_tokens: bool,
    pub laplace_attn_fn: bool,
    /// lucidrains default `true`: one global linear-attention context instead of one per group.
    pub reduce_group_non_causal_attn: bool,
}

impl FlashConfig {
    pub fn new(dim: usize, group_size: usize, query_key_dim: usize) -> Self {
        Self {
            dim,
            group_size,
            query_key_dim,
            expansion_factor: 2.0,
            causal: false,
            rotary_dim: None,
            norm: FlashNorm::LayerNorm,
            shift_tokens: false,
            laplace_attn_fn: false,
            reduce_group_non_causal_attn: true,
        }
    }
}

impl Flash {
    pub fn new(cfg: FlashConfig, vb: VarBuilder) -> Result<Self> {
        let hidden = (cfg.dim as f64 * cfg.expansion_factor) as usize;
        let (gamma, beta) = offset_scale_params(4, cfg.query_key_dim, vb.pp("qk_offset_scale"))?;
        let rotary = cfg
            .rotary_dim
            .map(|d| {
                RotaryEmbedding::with_layout(d, 10_000.0, RotaryLayout::Interleaved, vb.device())
            })
            .transpose()?;
        Ok(Self {
            group_size: cfg.group_size,
            causal: cfg.causal,
            shift_tokens: cfg.shift_tokens,
            laplace_attn_fn: cfg.laplace_attn_fn,
            reduce_group_non_causal_attn: cfg.reduce_group_non_causal_attn,
            norm: Norm::new(cfg.norm, cfg.dim, vb.pp("norm"))?,
            to_hidden: linear(cfg.dim, hidden * 2, vb.pp("to_hidden").pp("0"))?,
            to_qk: linear(cfg.dim, cfg.query_key_dim, vb.pp("to_qk").pp("0"))?,
            gamma,
            beta,
            rel_pos_bias: T5Bias::new(
                (cfg.query_key_dim as f64).sqrt(),
                cfg.causal,
                vb.pp("rel_pos_bias"),
            )?,
            rotary,
            to_out: linear(hidden, cfg.dim, vb.pp("to_out"))?,
        })
    }

    /// Shift the first half of the features one position to the right (zero at position 0).
    fn shift_first_half(x: &Tensor) -> Result<Tensor> {
        let (b, n, d) = x.dims3()?;
        let half = d.div_ceil(2);
        let first = x.narrow(2, 0, half)?;
        let shifted = Tensor::cat(
            &[
                &Tensor::zeros((b, 1, half), x.dtype(), x.device())?,
                &first.narrow(1, 0, n - 1)?,
            ],
            1,
        )?;
        Tensor::cat(&[&shifted, &x.narrow(2, half, d - half)?], 2)
    }

    /// `x`: `(b, n, dim)`; `mask`: optional `(b, n)` key keep-mask.
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, n, _) = x.dims3()?;
        let g = self.group_size;
        let mut normed = self.norm.forward(x)?;
        if self.shift_tokens {
            normed = Self::shift_first_half(&normed)?;
        }
        let hidden =
            candle_nn::ops::silu(&self.to_hidden.forward(&normed)?)?.chunk(2, D::Minus1)?;
        let (v, gate) = (hidden[0].clone(), &hidden[1]);
        let qk = candle_nn::ops::silu(&self.to_qk.forward(&normed)?)?;
        let parts = offset_scale(&qk, &self.gamma, &self.beta)?;
        let (mut quad_q, mut lin_q, mut quad_k, mut lin_k) = (
            parts[0].clone(),
            parts[1].clone(),
            parts[2].clone(),
            parts[3].clone(),
        );
        if let Some(mask) = mask {
            lin_k = lin_k.broadcast_mul(&mask.to_dtype(lin_k.dtype())?.unsqueeze(2)?)?;
        }
        if let Some(rot) = &self.rotary {
            let r = |t: &Tensor| rot.rotate(&t.unsqueeze(1)?, 0)?.squeeze(1);
            (quad_q, lin_q, quad_k, lin_k) = (r(&quad_q)?, r(&lin_q)?, r(&quad_k)?, r(&lin_k)?);
        }

        // Pad to a multiple of the group size; padded keys are masked out.
        let pad = (g - n % g) % g;
        let mut mask = mask.cloned();
        let pad_seq = |t: &Tensor| t.pad_with_zeros(1, 0, pad);
        let (quad_q, quad_k, lin_q, lin_k, v) = if pad > 0 {
            let m = match mask.take() {
                Some(m) => m,
                None => Tensor::ones((b, n), candle_core::DType::U8, x.device())?,
            };
            mask = Some(m.pad_with_zeros(1, 0, pad)?);
            (
                pad_seq(&quad_q)?,
                pad_seq(&quad_k)?,
                pad_seq(&lin_q)?,
                pad_seq(&lin_k)?,
                pad_seq(&v)?,
            )
        } else {
            (quad_q, quad_k, lin_q, lin_k, v)
        };
        let groups = (n + pad) / g;
        let grp = |t: &Tensor| t.reshape((b, groups, g, t.dim(D::Minus1)?));
        let (quad_q, quad_k, lin_q, lin_k, v) = (
            grp(&quad_q)?,
            grp(&quad_k)?,
            grp(&lin_q)?,
            grp(&lin_k)?,
            grp(&v)?,
        );

        // Quadratic attention within each group.
        let sim = (mm(&quad_q, &quad_k.t()?)? / g as f64)?
            .broadcast_add(&self.rel_pos_bias.forward(g, g, x.device())?)?;
        let mut attn = attn_fn(&sim, self.laplace_attn_fn)?;
        if let Some(m) = &mask {
            let keep = m.to_dtype(attn.dtype())?.reshape((b, groups, 1, g))?;
            attn = attn.broadcast_mul(&keep)?;
        }
        if self.causal {
            attn = masked_fill(&attn, &causal_mask(g, g, x.device())?, 0.0)?;
        }
        let quad_out = mm(&attn, &v)?;

        // Linear attention across groups.
        let lin_out = if self.causal {
            let kv = (mm(&lin_k.t()?, &v)? / g as f64)?; // (b, G, d, e)
            let kv = cumsum(&kv, 1)?;
            // Exclusive: group i sees groups < i.
            let kv = kv.pad_with_zeros(1, 1, 0)?.narrow(1, 0, groups)?;
            mm(&lin_q, &kv)?
        } else if self.reduce_group_non_causal_attn {
            let (d, e) = (lin_k.dim(3)?, v.dim(3)?);
            let k_flat = lin_k.reshape((b, groups * g, d))?;
            let v_flat = v.reshape((b, groups * g, e))?;
            let kv = (mm(&k_flat.t()?, &v_flat)? / n as f64)?; // (b, d, e)
            mm(&lin_q.reshape((b, groups * g, d))?, &kv)?.reshape((b, groups, g, e))?
        } else {
            let kv = (mm(&lin_k.t()?, &v)? / n as f64)?;
            mm(&lin_q, &kv)?
        };

        let e = v.dim(3)?;
        let merge = |t: &Tensor| t.reshape((b, groups * g, e))?.narrow(1, 0, n);
        let out = gate.mul(&(merge(&quad_out)? + merge(&lin_out)?)?)?;
        self.to_out.forward(&out)? + x
    }
}

impl crate::SelfAttention for Gau {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        Gau::forward(self, x, mask)
    }
}

impl crate::SelfAttention for Flash {
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        Flash::forward(self, x, mask)
    }
}
