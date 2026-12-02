//! Variable-length (ragged / packed) sequence attention using cumulative sequence offsets
//! (`cu_seqlens_q`, `cu_seqlens_k`), as in FlashAttention `flash_attn_varlen_func`.
//!
//! Packing variable-length sequences back-to-back into a single `(total_tokens, heads, dim_head)`
//! tensor eliminates padding waste and guarantees zero cross-document attention leakage in both
//! training and continuous-batching inference.

use candle_core::{Result, Tensor};

use crate::positional::alibi_bias;
use crate::utils::{
    KvRepeatLayout, MASK_VALUE, causal_mask, masked_fill, mm, repeat_kv_with_layout,
    softmax_last_dim_f32,
};

/// Options for [`varlen_scaled_dot_product_attention`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VarlenOptions {
    pub causal: bool,
    pub kv_repeat_layout: KvRepeatLayout,
    /// Softmax temperature; `None` means `dim_head^-0.5`.
    pub scale: Option<f64>,
    /// Optional Gemma-2 logit soft-clamping `tanh(sim / v) * v`.
    pub logit_softclamp: Option<f64>,
    /// Add per-head ALiBi slopes inside each packed sequence.
    pub alibi: bool,
    /// Restrict each query to keys within `sliding_window` tokens behind it (and ahead, if
    /// non-causal).
    pub sliding_window: Option<usize>,
}

fn validate_cu_seqlens(cu: &[usize], total: usize, name: &str) -> Result<()> {
    if cu.is_empty() {
        candle_core::bail!("{name} must have at least 1 entry (starting with 0)");
    }
    if cu[0] != 0 {
        candle_core::bail!("{name}[0] must be 0, got {}", cu[0]);
    }
    for w in cu.windows(2) {
        if w[1] < w[0] {
            candle_core::bail!("{name} must be non-decreasing: {} > {}", w[0], w[1]);
        }
    }
    if *cu.last().unwrap_or(&0) != total {
        candle_core::bail!(
            "{name} last entry ({}) must equal total tokens ({total})",
            cu.last().unwrap_or(&0)
        );
    }
    Ok(())
}

fn sliding_window_cond(
    i: usize,
    j: usize,
    window: usize,
    causal: bool,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let offset = j.saturating_sub(i);
    let mut blocked = Vec::with_capacity(i * j);
    for r in 0..i {
        let q_pos = r + offset;
        for c in 0..j {
            let too_far = if causal {
                c > q_pos || q_pos.saturating_sub(c) > window
            } else {
                q_pos.abs_diff(c) > window
            };
            blocked.push(u8::from(too_far));
        }
    }
    Tensor::from_vec(blocked, (1, 1, i, j), device)
}

/// Variable-length scaled dot-product attention over packed unpadded sequences.
///
/// * `q`: `(total_q, heads, dim_head)`
/// * `k`, `v`: `(total_k, kv_heads, dim_head)` (`heads` must be divisible by `kv_heads`)
/// * `cu_seqlens_q`, `cu_seqlens_k`: monotonic cumulative offsets `[0, l_0, l_0 + l_1, ...]` of
///   length `num_seqs + 1`, ending at `total_q` and `total_k`.
///
/// Returns `(total_q, heads, dim_head)` with strict isolation between sequences.
pub fn varlen_scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens_q: &[usize],
    cu_seqlens_k: &[usize],
    opts: &VarlenOptions,
) -> Result<Tensor> {
    let (total_q, heads, d) = q.dims3()?;
    let (total_k, kv_heads, kd) = k.dims3()?;
    let (vk, vkh, vd) = v.dims3()?;
    if (total_k, kv_heads, kd) != (vk, vkh, vd) || kd != d {
        candle_core::bail!("varlen q/k/v shape mismatch: q={q:?}, k={k:?}, v={v:?}");
    }
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        candle_core::bail!("heads ({heads}) must be a positive multiple of kv_heads ({kv_heads})");
    }
    if cu_seqlens_q.len() != cu_seqlens_k.len() {
        candle_core::bail!(
            "cu_seqlens_q len ({}) must match cu_seqlens_k len ({})",
            cu_seqlens_q.len(),
            cu_seqlens_k.len()
        );
    }
    validate_cu_seqlens(cu_seqlens_q, total_q, "cu_seqlens_q")?;
    validate_cu_seqlens(cu_seqlens_k, total_k, "cu_seqlens_k")?;
    if total_q == 0 {
        return Tensor::zeros((0, heads, d), q.dtype(), q.device());
    }

    let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt());

    #[cfg(feature = "flash-attn")]
    if matches!(q.device(), candle_core::Device::Cuda(_))
        && matches!(
            q.dtype(),
            candle_core::DType::F16 | candle_core::DType::BF16
        )
        && opts.logit_softclamp.is_none()
        && !opts.alibi
        && opts.sliding_window.is_none()
        && d <= 256
        && d.is_multiple_of(8)
        && (heads == kv_heads || opts.kv_repeat_layout == KvRepeatLayout::Contiguous)
    {
        let max_q = cu_seqlens_q
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let max_k = cu_seqlens_k
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0);
        let cu_q_u32: Vec<u32> = cu_seqlens_q.iter().map(|&v| v as u32).collect();
        let cu_k_u32: Vec<u32> = cu_seqlens_k.iter().map(|&v| v as u32).collect();
        let cu_q_t = Tensor::from_vec(cu_q_u32, cu_seqlens_q.len(), q.device())?;
        let cu_k_t = Tensor::from_vec(cu_k_u32, cu_seqlens_k.len(), q.device())?;
        return candle_flash_attn::flash_attn_varlen(
            &q.contiguous()?,
            &k.contiguous()?,
            &v.contiguous()?,
            &cu_q_t,
            &cu_k_t,
            max_q,
            max_k,
            scale as f32,
            opts.causal,
        );
    }

    let n_rep = heads / kv_heads;
    let num_seqs = cu_seqlens_q.len() - 1;
    let mut outs = Vec::with_capacity(num_seqs);

    for s in 0..num_seqs {
        let qs = cu_seqlens_q[s];
        let ql = cu_seqlens_q[s + 1] - qs;
        let ks = cu_seqlens_k[s];
        let kl = cu_seqlens_k[s + 1] - ks;
        if ql == 0 {
            continue;
        }
        if kl == 0 {
            outs.push(Tensor::zeros((ql, heads, d), q.dtype(), q.device())?);
            continue;
        }
        // Slice sequence `s` and arrange as `(1, h, len, d)`.
        let qi = q.narrow(0, qs, ql)?.transpose(0, 1)?.unsqueeze(0)?; // (1, h, ql, d)
        let ki = k.narrow(0, ks, kl)?.transpose(0, 1)?.unsqueeze(0)?; // (1, kvh, kl, d)
        let vi = v.narrow(0, ks, kl)?.transpose(0, 1)?.unsqueeze(0)?; // (1, kvh, kl, d)
        let ki = repeat_kv_with_layout(&ki, n_rep, opts.kv_repeat_layout)?;
        let vi = repeat_kv_with_layout(&vi, n_rep, opts.kv_repeat_layout)?;

        let mut sim = (mm(&qi, &ki.t()?)? * scale)?; // (1, h, ql, kl)
        if opts.alibi {
            let bias = alibi_bias(heads, ql, kl, q.device())?
                .to_dtype(sim.dtype())?
                .unsqueeze(0)?;
            sim = sim.broadcast_add(&bias)?;
        }
        if let Some(cap) = opts.logit_softclamp {
            sim = ((sim / cap)?.tanh()? * cap)?;
        }
        if let Some(win) = opts.sliding_window {
            let cond = sliding_window_cond(ql, kl, win, opts.causal, q.device())?;
            sim = masked_fill(&sim, &cond, MASK_VALUE)?;
        } else if opts.causal {
            sim = masked_fill(&sim, &causal_mask(ql, kl, q.device())?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&sim)?;
        let out = mm(&attn, &vi)?; // (1, h, ql, d)
        outs.push(out.squeeze(0)?.transpose(0, 1)?.contiguous()?); // (ql, h, d)
    }

    Tensor::cat(&outs, 0)
}

/// Pack a right-padded batch `x: (b, max_len, ...)` with `(b, max_len)` `u8` keep-mask into a
/// contiguous unpadded tensor `(total_tokens, ...)` and its `cu_seqlens` offsets.
///
/// Assumes kept tokens in each batch element form a contiguous prefix (standard right-padding).
/// Returns an error if a kept token appears after a masked token in any row.
pub fn pack_sequences(x: &Tensor, mask: &Tensor) -> Result<(Tensor, Vec<usize>)> {
    let (b, max_len) = mask.dims2()?;
    if x.rank() < 2 || x.dim(0)? != b || x.dim(1)? != max_len {
        candle_core::bail!(
            "pack_sequences: x shape {:?} incompatible with mask ({b}, {max_len})",
            x.dims()
        );
    }
    let rows = mask.to_vec2::<u8>()?;
    let mut cu = Vec::with_capacity(b + 1);
    cu.push(0usize);
    let mut pieces = Vec::with_capacity(b);
    let mut total = 0usize;
    for (i, row) in rows.iter().enumerate() {
        let mut seen_zero = false;
        let mut len = 0usize;
        for &m in row {
            if m != 0 {
                if seen_zero {
                    candle_core::bail!(
                        "pack_sequences requires right-padded masks (non-zero after zero in row {i})"
                    );
                }
                len += 1;
            } else {
                seen_zero = true;
            }
        }
        total += len;
        cu.push(total);
        if len > 0 {
            pieces.push(x.narrow(0, i, 1)?.squeeze(0)?.narrow(0, 0, len)?);
        }
    }
    if pieces.is_empty() {
        let mut shape = vec![0usize];
        shape.extend_from_slice(&x.dims()[2..]);
        return Ok((Tensor::zeros(shape, x.dtype(), x.device())?, cu));
    }
    Ok((Tensor::cat(&pieces, 0)?, cu))
}

/// Unpack a packed tensor `(total_tokens, ...)` and `cu_seqlens` back into a right-padded batch
/// `(num_seqs, max_len, ...)` with zeros in padding positions.
pub fn unpack_sequences(packed: &Tensor, cu_seqlens: &[usize], max_len: usize) -> Result<Tensor> {
    if packed.rank() < 1 {
        candle_core::bail!("unpack_sequences requires at least 1 dimension");
    }
    let total = packed.dim(0)?;
    validate_cu_seqlens(cu_seqlens, total, "cu_seqlens")?;
    let num_seqs = cu_seqlens.len() - 1;
    let tail = &packed.dims()[1..];
    let mut rows = Vec::with_capacity(num_seqs);
    for s in 0..num_seqs {
        let start = cu_seqlens[s];
        let len = cu_seqlens[s + 1] - start;
        if len > max_len {
            candle_core::bail!("sequence {s} length ({len}) exceeds max_len ({max_len})");
        }
        let seq = if len > 0 {
            packed.narrow(0, start, len)?
        } else {
            let mut shape = vec![0usize];
            shape.extend_from_slice(tail);
            Tensor::zeros(shape, packed.dtype(), packed.device())?
        };
        let padded = if len < max_len {
            seq.pad_with_zeros(0, 0, max_len - len)?
        } else {
            seq
        };
        rows.push(padded.unsqueeze(0)?);
    }
    if rows.is_empty() {
        let mut shape = vec![0, max_len];
        shape.extend_from_slice(tail);
        return Tensor::zeros(shape, packed.dtype(), packed.device());
    }
    Tensor::cat(&rows, 0)
}
