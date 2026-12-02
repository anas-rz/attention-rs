//! Native Sparse Attention (Yuan et al., DeepSeek, "Native Sparse Attention: Hardware-Aligned and
//! Natively Trainable Sparse Attention"), following lucidrains' `native-sparse-attention-pytorch`
//! (`SparseAttention`, its pure-PyTorch path). Three branches, mixed per head and token by a learned
//! sigmoid gate:
//!
//! 1. **compressed:** keys/values are cut into overlapping blocks (`compress_block_size`, stride
//!    `compress_block_sliding_stride`), each compressed to one token by an MLP, and attended to
//!    (plus learned memory key/values);
//! 2. **selected:** the compressed attention scores rank `selection_block_size` blocks; each query
//!    attends to its top `num_selected_blocks` blocks at full resolution (in causal mode also to its
//!    own block, causally);
//! 3. **sliding window:** exact local attention over `sliding_window_size`.
//!
//! As in the PyTorch module: RMSNorm prenorm, grouped-query kv heads with query heads grouped
//! `(kv_head, group)` (not x-transformers' `(group, kv_head)`), interleaved rotary on branches 2 and 3
//! only, and the compressed branch filling masked logits with `-f32::MAX / 10`.
//!
//! A fresh `VarMap` initialises the strategy gate to zero weights and biases (PyTorch starts the biases
//! at `[-2, -2, 2]` per head, favouring the sliding window); set them when training from scratch.

use candle_core::{D, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::local::{LocalAttentionConfig, local_attention};
use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{masked_fill, merge_heads, mm, softmax_last_dim_f32, split_heads};

#[derive(Debug, Clone)]
pub struct NsaConfig {
    pub dim: usize,
    pub dim_head: usize,
    pub heads: usize,
    pub kv_heads: Option<usize>,
    pub sliding_window_size: usize,
    pub compress_block_size: usize,
    pub compress_block_sliding_stride: usize,
    pub selection_block_size: usize,
    pub num_selected_blocks: usize,
    pub num_compressed_mem_kv: usize,
    pub causal: bool,
    /// RMSNorm before the projections (`norm.weight`).
    pub norm: bool,
    /// Multiply selected keys by a straight-through gate (numerically 1 in the forward pass).
    pub use_diff_topk: bool,
    /// Rank blocks once per kv head (scores averaged over its query heads) instead of per query head.
    pub query_heads_share_selected_kv: bool,
    /// Hidden size of the compression MLP relative to `compress_block_size * dim_head`.
    pub compress_mlp_expand_factor: f64,
}

impl NsaConfig {
    /// lucidrains defaults for the optional settings: one compressed memory kv, `norm = true`,
    /// shared selection, expand factor 1.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        dim_head: usize,
        heads: usize,
        sliding_window_size: usize,
        compress_block_size: usize,
        compress_block_sliding_stride: usize,
        selection_block_size: usize,
        num_selected_blocks: usize,
    ) -> Self {
        Self {
            dim,
            dim_head,
            heads,
            kv_heads: None,
            sliding_window_size,
            compress_block_size,
            compress_block_sliding_stride,
            selection_block_size,
            num_selected_blocks,
            num_compressed_mem_kv: 1,
            causal: false,
            norm: true,
            use_diff_topk: false,
            query_heads_share_selected_kv: true,
            compress_mlp_expand_factor: 1.0,
        }
    }
}

/// Two-layer compression MLP: `(n d) -> hidden -> relu -> d`.
#[derive(Debug, Clone)]
struct CompressMlp {
    l1: Linear,
    l2: Linear,
}

impl CompressMlp {
    fn new(d_in: usize, hidden: usize, d_out: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            l1: linear(d_in, hidden, vb.pp("1"))?,
            l2: linear(hidden, d_out, vb.pp("3"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.l2.forward(&self.l1.forward(x)?.relu()?)
    }
}

/// `(b, kvh, n, d)` → `(b, kvh * g, n, d)`, each kv head repeated `g` times consecutively.
fn repeat_groups(t: &Tensor, g: usize) -> Result<Tensor> {
    if g == 1 {
        return Ok(t.clone());
    }
    let (b, h, n, d) = t.dims4()?;
    t.unsqueeze(2)?
        .broadcast_as((b, h, g, n, d))?
        .reshape((b, h * g, n, d))
}

/// Softmax attention with query heads grouped `(kv_head, group)` over `k`'s heads; masked logits
/// are filled with `-f32::MAX / 10` (lucidrains' `attend`). `mask`: broadcastable to `(b, h, i, j)`
/// keep-mask (u8). Returns `(out, sim)` with `sim` the masked, scaled logits `(b, h, i, j)`.
fn attend_grouped(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<(Tensor, Tensor)> {
    let (h, kh) = (q.dim(1)?, k.dim(1)?);
    let g = h / kh;
    let (k, v) = (repeat_groups(k, g)?, repeat_groups(v, g)?);
    let mut sim = (mm(q, &k.t()?)? * scale)?;
    if let Some(m) = mask {
        sim = masked_fill(&sim, &m.eq(0u8)?, -f32::MAX / 10.0)?;
    }
    let attn = softmax_last_dim_f32(&sim)?;
    Ok((mm(&attn, &v)?, sim))
}

#[derive(Debug, Clone)]
pub struct SparseAttention {
    cfg: NsaConfig,
    kv_heads: usize,
    scale: f64,
    norm: Option<Tensor>,
    to_qkv: Linear,
    rotary: RotaryEmbedding,
    /// `(2, kv_heads, num_mem, dim_head)`.
    compress_mem_kv: Tensor,
    k_intrablock: Tensor,
    v_intrablock: Tensor,
    k_compress: CompressMlp,
    v_compress: CompressMlp,
    to_strategy: Linear,
    combine_heads: Linear,
}

impl SparseAttention {
    pub fn new(cfg: NsaConfig, vb: VarBuilder) -> Result<Self> {
        let kv_heads = cfg.kv_heads.unwrap_or(cfg.heads);
        if cfg.heads == 0 || kv_heads == 0 || cfg.dim_head == 0 {
            candle_core::bail!(
                "heads ({}), kv_heads ({kv_heads}), and dim_head ({}) must be > 0",
                cfg.heads,
                cfg.dim_head
            );
        }
        if !cfg.heads.is_multiple_of(kv_heads) {
            candle_core::bail!(
                "heads ({}) must be divisible by kv_heads ({kv_heads})",
                cfg.heads
            );
        }
        if cfg.compress_block_sliding_stride == 0
            || cfg.compress_block_size < cfg.compress_block_sliding_stride
        {
            candle_core::bail!(
                "compress_block_size ({}) must be >= compress_block_sliding_stride ({}) > 0",
                cfg.compress_block_size,
                cfg.compress_block_sliding_stride
            );
        }
        if cfg.selection_block_size == 0
            || !cfg
                .selection_block_size
                .is_multiple_of(cfg.compress_block_sliding_stride)
        {
            candle_core::bail!(
                "selection_block_size ({}) must be a positive multiple of compress_block_sliding_stride ({})",
                cfg.selection_block_size,
                cfg.compress_block_sliding_stride
            );
        }
        if cfg.num_compressed_mem_kv == 0 {
            candle_core::bail!("num_compressed_mem_kv must be > 0");
        }
        let (dh, h) = (cfg.dim_head, cfg.heads);
        let compress_dim = cfg.compress_block_size * dh;
        let hidden = (cfg.compress_mlp_expand_factor * compress_dim as f64) as usize;
        let zeros = Init::Const(0.0);
        let block_pos =
            |name: &str| vb.get_with_hints((kv_heads, cfg.compress_block_size, dh), name, zeros);
        Ok(Self {
            kv_heads,
            scale: (dh as f64).powf(-0.5),
            norm: cfg
                .norm
                .then(|| {
                    vb.pp("norm")
                        .get_with_hints(cfg.dim, "weight", Init::Const(1.0))
                })
                .transpose()?,
            to_qkv: linear_no_bias(cfg.dim, (h + 2 * kv_heads) * dh, vb.pp("to_qkv"))?,
            rotary: RotaryEmbedding::with_layout(
                dh,
                10_000.0,
                RotaryLayout::Interleaved,
                vb.device(),
            )?,
            compress_mem_kv: vb.get_with_hints(
                (2, kv_heads, cfg.num_compressed_mem_kv, dh),
                "compress_mem_kv",
                zeros,
            )?,
            k_intrablock: block_pos("k_intrablock_positions")?,
            v_intrablock: block_pos("v_intrablock_positions")?,
            k_compress: CompressMlp::new(compress_dim, hidden, dh, vb.pp("k_compress"))?,
            v_compress: CompressMlp::new(compress_dim, hidden, dh, vb.pp("v_compress"))?,
            to_strategy: linear(cfg.dim, 3 * h, vb.pp("to_strategy_combine").pp("0"))?,
            combine_heads: linear_no_bias(h * dh, cfg.dim, vb.pp("combine_heads"))?,
            cfg,
        })
    }

    /// Overlapping compression windows of the first `num_blocks * stride` positions:
    /// `(b, kvh, n, d)` → `(b, kvh, w, block * d)` (with intra-block positions added).
    fn compress_windows(
        &self,
        t: &Tensor,
        num_blocks: usize,
        positions: &Tensor,
    ) -> Result<Tensor> {
        let (b, h, _, d) = t.dims4()?;
        let (block, stride) = (
            self.cfg.compress_block_size,
            self.cfg.compress_block_sliding_stride,
        );
        let padded = t
            .narrow(2, 0, num_blocks * stride)?
            .pad_with_zeros(2, block - stride, 0)?;
        let windows: Vec<Tensor> = (0..num_blocks)
            .map(|w| padded.narrow(2, w * stride, block))
            .collect::<Result<_>>()?;
        let windows = Tensor::stack(&windows, 2)?; // (b, h, w, block, d)
        windows
            .broadcast_add(&positions.unsqueeze(0)?.unsqueeze(2)?)?
            .reshape((b, h, num_blocks, block * d))
    }
}

impl crate::SelfAttention for SparseAttention {
    /// Masks are not supported (the PyTorch module has none).
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        if mask.is_some() {
            candle_core::bail!("masking is not supported for native sparse attention");
        }
        let cfg = &self.cfg;
        let (b, n, _) = x.dims3()?;
        let (h, kvh, dh) = (cfg.heads, self.kv_heads, cfg.dim_head);
        let groups = h / kvh;
        let device = x.device();
        let stride = cfg.compress_block_sliding_stride;
        let num_compress_blocks = n / stride;
        let sel_bs = cfg.selection_block_size;
        let padded_len = n.div_ceil(sel_bs) * sel_bs;
        let num_fine_blocks = padded_len / sel_bs;

        let inp = match &self.norm {
            Some(w) => {
                // nn.RMSNorm with eps = f32::EPSILON.
                let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
                x.broadcast_div(&(ms + f32::EPSILON as f64)?.sqrt()?)?
                    .broadcast_mul(w)?
            }
            None => x.clone(),
        };
        let qkv = self.to_qkv.forward(&inp)?;
        let q = split_heads(&qkv.narrow(2, 0, h * dh)?, h)?;
        let k = split_heads(&qkv.narrow(2, h * dh, kvh * dh)?, kvh)?;
        let v = split_heads(&qkv.narrow(2, (h + kvh) * dh, kvh * dh)?, kvh)?;

        // 1. Compressed attention.
        let m = cfg.num_compressed_mem_kv;
        let mem = |i: usize| -> Result<Tensor> {
            self.compress_mem_kv
                .get(i)?
                .unsqueeze(0)?
                .broadcast_as((b, kvh, m, dh))
        };
        let (ck, cv) = if num_compress_blocks > 0 {
            let ck = self.k_compress.forward(&self.compress_windows(
                &k,
                num_compress_blocks,
                &self.k_intrablock,
            )?)?;
            let cv = self.v_compress.forward(&self.compress_windows(
                &v,
                num_compress_blocks,
                &self.v_intrablock,
            )?)?;
            (
                Tensor::cat(&[&mem(0)?, &ck], 2)?,
                Tensor::cat(&[&mem(1)?, &cv], 2)?,
            )
        } else {
            (mem(0)?.contiguous()?, mem(1)?.contiguous()?)
        };
        let cmask = cfg
            .causal
            .then(|| {
                // Query i sees compressed block w once the block has ended before i.
                let data: Vec<u8> = (0..n)
                    .flat_map(|i| {
                        (0..m + num_compress_blocks).map(move |j| {
                            let end = if j < m {
                                -1
                            } else {
                                (((j - m) + 1) * stride) as i64 - 1
                            };
                            u8::from(end < i as i64)
                        })
                    })
                    .collect();
                Tensor::from_vec(data, (1, 1, n, m + num_compress_blocks), device)
            })
            .transpose()?;
        let (compressed_out, csim) = attend_grouped(&q, &ck, &cv, cmask.as_ref(), self.scale)?;

        // Rotary for the fine and sliding branches.
        let q = self.rotary.rotate(&q, 0)?;
        let k = self.rotary.rotate(&k, 0)?;

        // 2. Fine attention over the selected blocks.
        let mut importance = csim.narrow(3, m, num_compress_blocks)?; // (b, h, n, w)
        let (sel_heads, fine_groups) = if cfg.query_heads_share_selected_kv {
            let w = importance.dim(3)?;
            importance = importance.reshape((b, kvh, groups, n, w))?.mean(2)?;
            (kvh, groups)
        } else {
            (h, 1)
        };
        let mut num_selected = cfg.num_selected_blocks.min(num_compress_blocks);
        if num_selected > 0 {
            if stride != sel_bs {
                let per_fine = sel_bs / stride;
                let len = importance.dim(3)? / per_fine * per_fine;
                importance = importance.narrow(3, 0, len)?;
                if len > 0 {
                    let j = len / per_fine;
                    importance = importance
                        .reshape((b, sel_heads, n, j, per_fine))?
                        .mean(4)?;
                    let diag: Vec<u8> = (0..n)
                        .flat_map(|i| (0..j).map(move |c| u8::from(i / sel_bs == c)))
                        .collect();
                    let diag = Tensor::from_vec(diag, (1, 1, n, j), device)?;
                    importance = masked_fill(&importance, &diag, -f32::MAX)?;
                }
            }
            let dummy = Tensor::full(-1e3f32, (b, sel_heads, n, 1), device)?
                .to_dtype(importance.dtype())?;
            let scores = softmax_last_dim_f32(&Tensor::cat(&[&dummy, &importance], 3)?)?;
            importance = scores.narrow(3, 1, importance.dim(3)?)?;
        }
        num_selected = num_selected.min(importance.dim(3)?);

        let pad = padded_len - n;
        let pad_seq = |t: &Tensor| t.pad_with_zeros(2, 0, pad);
        let (fq, fk, fv) = (pad_seq(&q)?, pad_seq(&k)?, pad_seq(&v)?);
        let fine_out = if num_selected > 0 {
            let order = importance
                .contiguous()?
                .arg_sort_last_dim(false)?
                .narrow(3, 0, num_selected)?
                .contiguous()?;
            let values = importance.contiguous()?.gather(&order, 3)?;
            let mut keep = values.gt(1e-10)?; // (b, sh, n, sel)
            let mut indices = order;
            let mut gates = cfg
                .use_diff_topk
                .then(|| -> Result<Tensor> {
                    // straight_through(values, 1.) = values + (1 - values)
                    values.add(&values.affine(-1.0, 1.0)?)
                })
                .transpose()?;
            if pad > 0 {
                keep = keep.pad_with_zeros(2, 0, pad)?;
                indices = indices.pad_with_zeros(2, 0, pad)?;
                gates = gates.map(|g| g.pad_with_zeros(2, 0, pad)).transpose()?;
            }
            let i_len = padded_len;
            // Keep-mask per selected key: (b, sh, I, S * bs).
            let mut sel_blocks = num_selected;
            let key_keep = if cfg.causal {
                let own: Vec<u32> = (0..i_len).map(|i| (i / sel_bs) as u32).collect();
                let own = Tensor::from_vec(own, (1, 1, i_len, 1), device)?
                    .broadcast_as((b, sel_heads, i_len, 1))?;
                indices = Tensor::cat(&[&indices, &own.contiguous()?], 3)?;
                // The own block's gate is 1.
                let ones = Tensor::ones((b, sel_heads, i_len, 1), x.dtype(), device)?;
                gates = gates.map(|g| Tensor::cat(&[&g, &ones], 3)).transpose()?;
                sel_blocks += 1;
                let sel_keep = keep
                    .unsqueeze(4)?
                    .broadcast_as((b, sel_heads, i_len, num_selected, sel_bs))?
                    .reshape((b, sel_heads, i_len, num_selected * sel_bs))?;
                let tril: Vec<u8> = (0..i_len)
                    .flat_map(|i| (0..sel_bs).map(move |j| u8::from(j <= i % sel_bs)))
                    .collect();
                let tril = Tensor::from_vec(tril, (1, 1, i_len, sel_bs), device)?
                    .broadcast_as((b, sel_heads, i_len, sel_bs))?;
                Tensor::cat(&[&sel_keep, &tril.contiguous()?], 3)?
            } else {
                keep.unsqueeze(4)?
                    .broadcast_as((b, sel_heads, i_len, num_selected, sel_bs))?
                    .reshape((b, sel_heads, i_len, num_selected * sel_bs))?
            };

            // Gather the selected blocks for every query: (b, sh, I, S * bs, d).
            let blocks = |t: &Tensor| -> Result<Tensor> {
                let t = if cfg.query_heads_share_selected_kv {
                    t.clone()
                } else {
                    repeat_groups(t, groups)?
                };
                t.reshape((b, sel_heads, num_fine_blocks, sel_bs * dh))
            };
            let idx = indices
                .reshape((b, sel_heads, i_len * sel_blocks, 1))?
                .broadcast_as((b, sel_heads, i_len * sel_blocks, sel_bs * dh))?
                .contiguous()?;
            let gather = |t: &Tensor| -> Result<Tensor> {
                blocks(t)?
                    .contiguous()?
                    .gather(&idx, 2)?
                    .reshape((b, sel_heads, i_len, sel_blocks, sel_bs, dh))
            };
            let mut gk = gather(&fk)?;
            let gv = gather(&fv)?;
            if let Some(g) = &gates {
                gk = gk.broadcast_mul(&g.reshape((b, sel_heads, i_len, sel_blocks, 1, 1))?)?;
            }
            let jl = sel_blocks * sel_bs;
            let gk = gk.reshape((b * sel_heads * i_len, jl, dh))?;
            let gv = gv.reshape((b * sel_heads * i_len, jl, dh))?;
            // Queries: (b, sh, fg, I, d) -> (b * sh * I, fg, d).
            let fqg = fq
                .reshape((b, sel_heads, fine_groups, i_len, dh))?
                .permute((0, 1, 3, 2, 4))?
                .contiguous()?
                .reshape((b * sel_heads * i_len, fine_groups, dh))?;
            let mut fsim = (mm(&fqg, &gk.t()?)? * self.scale)?; // (b sh I, fg, J)
            let cond = key_keep.reshape((b * sel_heads * i_len, 1, jl))?.eq(0u8)?;
            fsim = masked_fill(&fsim, &cond, -f32::MAX)?;
            let fattn = softmax_last_dim_f32(&fsim)?;
            mm(&fattn, &gv)?
                .reshape((b, sel_heads, i_len, fine_groups, dh))?
                .permute((0, 1, 3, 2, 4))?
                .contiguous()?
                .reshape((b, h, i_len, dh))?
                .narrow(2, 0, n)?
        } else {
            // No blocks to select: block-diagonal attention within selection blocks.
            let w = num_fine_blocks;
            let to_blocks = |t: &Tensor| -> Result<Tensor> {
                let hh = t.dim(1)?;
                t.reshape((b, hh, w, sel_bs, dh))?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((b * w, hh, sel_bs, dh))
            };
            let mask = cfg
                .causal
                .then(|| {
                    let tril: Vec<u8> = (0..sel_bs)
                        .flat_map(|i| (0..sel_bs).map(move |j| u8::from(j <= i)))
                        .collect();
                    Tensor::from_vec(tril, (1, 1, sel_bs, sel_bs), device)
                })
                .transpose()?;
            let (out, _) = attend_grouped(
                &to_blocks(&fq)?,
                &to_blocks(&fk)?,
                &to_blocks(&fv)?,
                mask.as_ref(),
                self.scale,
            )?;
            out.reshape((b, w, h, sel_bs, dh))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, h, padded_len, dh))?
                .narrow(2, 0, n)?
        };

        // 3. Sliding window (exact window size, no extra rotary).
        let mut lcfg = LocalAttentionConfig::new(cfg.sliding_window_size, cfg.causal);
        lcfg.exact_windowsize = true;
        let sliding_out = local_attention(
            &q,
            &repeat_groups(&k, groups)?,
            &repeat_groups(&v, groups)?,
            None,
            &lcfg,
            None,
        )?;

        // Combine the branches.
        let weights = candle_nn::ops::sigmoid(&self.to_strategy.forward(&inp)?)?
            .reshape((b, n, h, 3))?
            .permute((3, 0, 2, 1))?
            .unsqueeze(4)?; // (3, b, h, n, 1)
        let out = ((compressed_out.broadcast_mul(&weights.get(0)?)?
            + fine_out.broadcast_mul(&weights.get(1)?)?)?
            + sliding_out.broadcast_mul(&weights.get(2)?)?)?;
        self.combine_heads.forward(&merge_heads(&out)?)
    }
}
