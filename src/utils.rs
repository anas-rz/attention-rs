//! Shared tensor helpers used by every attention variant.
//!
//! Conventions (mirroring lucidrains' PyTorch code):
//! * activations are `(batch, seq, dim)`; per-head tensors are `(batch, heads, seq, dim_head)`
//! * key padding masks are `(batch, seq)` `u8` tensors where **1 = keep**, 0 = masked out.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

use candle_core::{D, DType, Device, DeviceLocation, Result, Tensor};

/// Large negative value used to mask logits before softmax (like `-torch.finfo(dtype).max`).
pub const MASK_VALUE: f32 = -1e30;

/// Largest finite negative mask value safe for `dtype` (`-65504.0` for `F16`, [`MASK_VALUE`]
/// otherwise). Prevents `F16` overflow to `-inf`.
pub fn mask_value_for(dtype: DType) -> f32 {
    match dtype {
        DType::F16 => -65504.0,
        _ => MASK_VALUE,
    }
}

/// Batched matmul that makes operands contiguous only when needed.
pub fn mm(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let a_owned;
    let a = if a.is_contiguous() {
        a
    } else {
        a_owned = a.contiguous()?;
        &a_owned
    };
    let b_owned;
    let b = if b.is_contiguous() {
        b
    } else {
        b_owned = b.contiguous()?;
        &b_owned
    };
    a.matmul(b)
}

/// Softmax along the last dimension, accumulating in `F32` when `x` is `F16` or `BF16`.
///
/// Uses Candle's fused `softmax_last_dim` kernel during inference (`!x.track_op()`), and
/// automatically uses the differentiable `softmax(..., D::Minus1)` op when autograd is tracking
/// `x` (because `candle_nn::ops::softmax_last_dim` uses `apply_op1_no_bwd`).
pub fn softmax_last_dim_f32(x: &Tensor) -> Result<Tensor> {
    let dtype = x.dtype();
    let use_bwd = x.track_op();
    let run = |t: &Tensor| -> Result<Tensor> {
        if use_bwd {
            candle_nn::ops::softmax(t, D::Minus1)
        } else if t.is_contiguous() {
            candle_nn::ops::softmax_last_dim(t)
        } else {
            candle_nn::ops::softmax_last_dim(&t.contiguous()?)
        }
    };
    if matches!(dtype, DType::F16 | DType::BF16) {
        run(&x.to_dtype(DType::F32)?)?.to_dtype(dtype)
    } else {
        run(x)
    }
}

/// Softmax along `dim`, accumulating in `F32` when `x` is `F16` or `BF16`.
pub fn softmax_f32<Dim: candle_core::shape::Dim>(x: &Tensor, dim: Dim) -> Result<Tensor> {
    let dtype = x.dtype();
    if matches!(dtype, DType::F16 | DType::BF16) {
        candle_nn::ops::softmax(&x.to_dtype(DType::F32)?, dim)?.to_dtype(dtype)
    } else {
        candle_nn::ops::softmax(x, dim)
    }
}

/// L2-normalise along the last dim (`x / max(‖x‖₂, 1e-12)`), accumulating in `F32` for `F16`/`BF16`.
pub fn l2norm_last_dim(t: &Tensor) -> Result<Tensor> {
    let dtype = t.dtype();
    if matches!(dtype, DType::F16 | DType::BF16) {
        let tf = t.to_dtype(DType::F32)?;
        let n = tf.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-12)?;
        tf.broadcast_div(&n)?.to_dtype(dtype)
    } else {
        let n = t.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-12)?;
        t.broadcast_div(&n)
    }
}

/// `b n (h d) -> b h n d`
pub fn split_heads(x: &Tensor, heads: usize) -> Result<Tensor> {
    let (b, n, hd) = x.dims3()?;
    x.reshape((b, n, heads, hd / heads))?
        .transpose(1, 2)?
        .contiguous()
}

/// `b h n d -> b n (h d)`
pub fn merge_heads(x: &Tensor) -> Result<Tensor> {
    let (b, h, n, d) = x.dims4()?;
    x.transpose(1, 2)?.contiguous()?.reshape((b, n, h * d))
}

/// How key/value heads are repeated when `kv_heads < heads` (GQA / MQA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvRepeatLayout {
    /// Lucidrains / x-transformers ordering: `(b, kvh, n, d) -> (b, r * kvh, n, d)` so query
    /// head `i` reads kv head `i % kvh`.
    #[default]
    Interleaved,
    /// HuggingFace / Llama / Mistral / Qwen / Gemma ordering: `(b, kvh, n, d) -> (b, kvh * r, n, d)`
    /// so query head `i` reads kv head `i / n_rep`.
    Contiguous,
}

/// Repeat key/value heads for grouped-query attention using the given [`KvRepeatLayout`].
pub fn repeat_kv_with_layout(x: &Tensor, n_rep: usize, layout: KvRepeatLayout) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    match layout {
        KvRepeatLayout::Interleaved => x.repeat((1, n_rep, 1, 1)),
        KvRepeatLayout::Contiguous => {
            let (b, kvh, n, d) = x.dims4()?;
            x.unsqueeze(2)?
                .broadcast_as((b, kvh, n_rep, n, d))?
                .reshape((b, kvh * n_rep, n, d))
        }
    }
}

/// Repeat key/value heads for grouped-query attention: `(b, kv_h, n, d) -> (b, kv_h * n_rep, n, d)`.
///
/// Uses lucidrains' `'b kvh n d -> b (r kvh) n d'` ordering, i.e. query head `i` reads kv head
/// `i % kv_h`. For HuggingFace / Llama contiguous grouping, use [`repeat_kv_with_layout`] with
/// [`KvRepeatLayout::Contiguous`].
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    repeat_kv_with_layout(x, n_rep, KvRepeatLayout::Interleaved)
}

/// Fill `x` with `value` wherever `cond` is non-zero. `cond` is broadcast to `x`'s shape.
///
/// For `F16` tensors, `value` is clamped to `[-65504.0, 65504.0]` so large `f32` mask sentinels
/// never overflow to `±inf`.
pub fn masked_fill(x: &Tensor, cond: &Tensor, value: f32) -> Result<Tensor> {
    let value = if x.dtype() == DType::F16 {
        value.clamp(-65504.0, 65504.0)
    } else {
        value
    };
    let fill = Tensor::new(value, x.device())?
        .to_dtype(x.dtype())?
        .broadcast_as(x.shape())?;
    cond.broadcast_as(x.shape())?.where_cond(&fill, x)
}

/// Maximum square side cached per device for [`causal_mask`] (`8192 × 8192` u8 = 64 MiB).
const CAUSAL_MASK_CACHE_MAX: usize = 8192;

fn causal_mask_cache() -> &'static RwLock<HashMap<DeviceLocation, Tensor>> {
    static CACHE: OnceLock<RwLock<HashMap<DeviceLocation, Tensor>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn build_square_causal_mask(side: usize, device: &Device) -> Result<Tensor> {
    let data: Vec<u8> = (0..side)
        .flat_map(|r| (0..side).map(move |c| u8::from(c > r)))
        .collect();
    Tensor::from_vec(data, (side, side), device)
}

/// `(i, j)` u8 mask that is 1 where query `i` must NOT see key `j` under causal masking.
/// Handles `j > i` (e.g. cached keys) by right-aligning queries to keys.
///
/// Backed by a per-device growable upper-triangular cache so repeated calls avoid host
/// allocations and host-to-device copies.
pub fn causal_mask(i: usize, j: usize, device: &Device) -> Result<Tensor> {
    let offset = j.saturating_sub(i);
    let need = i.max(j);
    if need == 0 {
        return Tensor::zeros((i, j), DType::U8, device);
    }
    if need > CAUSAL_MASK_CACHE_MAX {
        let data: Vec<u8> = (0..i)
            .flat_map(|r| (0..j).map(move |c| u8::from(c > r + offset)))
            .collect();
        return Tensor::from_vec(data, (i, j), device);
    }
    let loc = device.location();
    if let Ok(guard) = causal_mask_cache().read()
        && let Some(cached) = guard.get(&loc)
        && cached.dim(0)? >= need
    {
        return cached.narrow(0, offset, i)?.narrow(1, 0, j);
    }
    let cap = need.next_power_of_two().clamp(64, CAUSAL_MASK_CACHE_MAX);
    let mask = build_square_causal_mask(cap, device)?;
    if let Ok(mut guard) = causal_mask_cache().write() {
        let replace = guard
            .get(&loc)
            .and_then(|existing| existing.dim(0).ok())
            .is_none_or(|dim| dim < cap);
        if replace {
            guard.insert(loc, mask.clone());
        }
    }
    mask.narrow(0, offset, i)?.narrow(1, 0, j)
}

/// Turn a `(b, j)` keep-mask into a `(b, 1, 1, j)` "is masked" condition for logits.
pub fn key_mask_to_cond(mask: &Tensor) -> Result<Tensor> {
    let (b, j) = mask.dims2()?;
    mask.eq(0u8)?.reshape((b, 1, 1, j))
}

/// Reference softmax attention: `softmax(q k^T * scale + bias, masked) v`.
///
/// * `q`: `(b, h, i, d)`, `k`/`v`: `(b, h, j, d)`
/// * `mask`: optional `(b, j)` key keep-mask
/// * `bias`: optional additive bias broadcastable to `(b, h, i, j)` (e.g. ALiBi)
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    causal: bool,
    bias: Option<&Tensor>,
    scale: Option<f64>,
) -> Result<Tensor> {
    let d = q.dim(D::Minus1)?;
    let scale = scale.unwrap_or(1.0 / (d as f64).sqrt());
    let mut sim = (mm(q, &k.t()?)? * scale)?;
    if let Some(bias) = bias {
        let bias = if bias.dtype() == sim.dtype() {
            bias.clone()
        } else {
            bias.to_dtype(sim.dtype())?
        };
        sim = sim.broadcast_add(&bias)?;
    }
    if let Some(mask) = mask {
        sim = masked_fill(&sim, &key_mask_to_cond(mask)?, MASK_VALUE)?;
    }
    if causal {
        let (i, j) = (sim.dim(D::Minus2)?, sim.dim(D::Minus1)?);
        sim = masked_fill(&sim, &causal_mask(i, j, q.device())?, MASK_VALUE)?;
    }
    let attn = softmax_last_dim_f32(&sim)?;
    mm(&attn, v)
}

/// Pad dimension `dim` of `x` on the right with zeros until its length is a multiple of `multiple`.
/// Returns the padded tensor and the amount of padding added.
pub fn pad_to_multiple(x: &Tensor, dim: usize, multiple: usize) -> Result<(Tensor, usize)> {
    let n = x.dim(dim)?;
    let rem = n % multiple;
    if rem == 0 {
        return Ok((x.clone(), 0));
    }
    let pad = multiple - rem;
    Ok((x.pad_with_zeros(dim, 0, pad)?, pad))
}

/// Small deterministic RNG (xorshift64* + Box-Muller) so random-feature methods are reproducible
/// without relying on backend seeding support.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in (0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn normal_tensor(&mut self, rows: usize, cols: usize, device: &Device) -> Result<Tensor> {
        let data: Vec<f32> = (0..rows * cols).map(|_| self.normal() as f32).collect();
        Tensor::from_vec(data, (rows, cols), device)
    }
}

/// Convenience: f32 tensor filled from a closure over `(row, col)`.
pub fn tensor_from_fn(
    rows: usize,
    cols: usize,
    device: &Device,
    f: impl Fn(usize, usize) -> f32,
) -> Result<Tensor> {
    let data: Vec<f32> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c)))
        .map(|(r, c)| f(r, c))
        .collect();
    Tensor::from_vec(data, (rows, cols), device)?.to_dtype(DType::F32)
}

/// Prefix sum along `dim` that works for any rank / layout (candle's `cumsum` on an inner dim of
/// a high-rank tensor can hit non-contiguous matmul layouts).
pub fn cumsum(x: &Tensor, dim: usize) -> Result<Tensor> {
    let last = x.rank() - 1;
    if dim == last {
        return x.contiguous()?.cumsum(last);
    }
    x.transpose(dim, last)?
        .contiguous()?
        .cumsum(last)?
        .transpose(dim, last)?
        .contiguous()
}
