//! Shared tensor helpers used by every attention variant.
//!
//! Conventions (mirroring lucidrains' PyTorch code):
//! * activations are `(batch, seq, dim)`; per-head tensors are `(batch, heads, seq, dim_head)`
//! * key padding masks are `(batch, seq)` `u8` tensors where **1 = keep**, 0 = masked out.

use candle_core::{D, DType, Device, Result, Tensor};

/// Large negative value used to mask logits before softmax (like `-torch.finfo(dtype).max`).
pub const MASK_VALUE: f32 = -1e30;

/// Batched matmul that makes both operands contiguous first (candle requires it for most layouts).
pub fn mm(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    a.contiguous()?.matmul(&b.contiguous()?)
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

/// Repeat key/value heads for grouped-query attention: `(b, kv_h, n, d) -> (b, kv_h * n_rep, n, d)`.
///
/// Uses lucidrains' `'b kvh n d -> b (r kvh) n d'` ordering, i.e. query head `i` reads kv head
/// `i % kv_h` (the HF/Llama convention would be `i / n_rep`).
pub fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    x.repeat((1, n_rep, 1, 1))
}

/// Fill `x` with `value` wherever `cond` is non-zero. `cond` is broadcast to `x`'s shape.
pub fn masked_fill(x: &Tensor, cond: &Tensor, value: f32) -> Result<Tensor> {
    let fill = Tensor::new(value, x.device())?
        .to_dtype(x.dtype())?
        .broadcast_as(x.shape())?;
    cond.broadcast_as(x.shape())?.where_cond(&fill, x)
}

/// `(i, j)` u8 mask that is 1 where query `i` must NOT see key `j` under causal masking.
/// Handles `j > i` (e.g. cached keys) by right-aligning queries to keys.
pub fn causal_mask(i: usize, j: usize, device: &Device) -> Result<Tensor> {
    let offset = j.saturating_sub(i);
    let data: Vec<u8> = (0..i)
        .flat_map(|r| (0..j).map(move |c| u8::from(c > r + offset)))
        .collect();
    Tensor::from_vec(data, (i, j), device)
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
        sim = sim.broadcast_add(bias)?;
    }
    if let Some(mask) = mask {
        sim = masked_fill(&sim, &key_mask_to_cond(mask)?, MASK_VALUE)?;
    }
    if causal {
        let (i, j) = (sim.dim(D::Minus2)?, sim.dim(D::Minus1)?);
        sim = masked_fill(&sim, &causal_mask(i, j, q.device())?, MASK_VALUE)?;
    }
    let attn = candle_nn::ops::softmax_last_dim(&sim.contiguous()?)?;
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
