//! Programmable block-sparse attention (`FlexAttention`-style) built from two composable
//! primitives:
//!
//! 1. [`BlockMask`]: partitions the `(q_len, kv_len)` attention grid into `(block_q, block_k)`
//!    tiles classified as **Empty** (skipped completely), **Full** (run unmasked), or **Partial**
//!    (masked using a cached tile mask).
//! 2. [`ScoreMod`]: modifies scaled attention logits tile-by-tile before softmax (e.g.
//!    [`SoftcapMod`], [`AlibiMod`], [`ChainMod`], or custom [`FnScoreMod`]).
//!
//! This unifies causal, sliding-window, Prefix-LM, packed multi-document, StreamingLLM, and
//! arbitrary sparse patterns (BigBird, dilated, strided) under one tiled online-softmax engine.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use candle_core::{D, DType, Device, DeviceLocation, Result, Tensor};

use crate::positional::alibi_slopes;
use crate::utils::{KvRepeatLayout, MASK_VALUE, masked_fill, mm, repeat_kv_with_layout};

/// Classification of a single `(q_block, k_block)` tile inside a [`BlockMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileKind {
    /// Every pair in the tile is masked out; skipped completely during attention.
    Empty,
    /// Every pair in the tile is attendable; computed unmasked.
    Full,
    /// Boundary tile containing both attendable and masked pairs.
    Partial,
}

#[derive(Debug, Clone)]
enum TileEntry {
    Empty,
    Full,
    Partial {
        /// Row-major `(ql, kl)` mask where `1` = blocked, `0` = attendable.
        blocked: Vec<u8>,
        ql: usize,
        kl: usize,
    },
}

type TileCache = Arc<RwLock<HashMap<(DeviceLocation, usize, usize), Tensor>>>;

/// Precomputed block-sparse mask over `(q_len, kv_len)`.
///
/// Build once per sequence/batch layout and reuse across all transformer layers; partial tile
/// masks are uploaded to each target device lazily and cached.
#[derive(Debug, Clone)]
pub struct BlockMask {
    q_len: usize,
    kv_len: usize,
    block_q: usize,
    block_k: usize,
    q_blocks: usize,
    kv_blocks: usize,
    tiles: Vec<TileEntry>,
    empty_count: usize,
    full_count: usize,
    partial_count: usize,
    /// Row-level keep indicator: `true` if query row `r` has at least one attendable key.
    row_has_key: Vec<bool>,
    device_cache: TileCache,
}

impl BlockMask {
    /// Build a [`BlockMask`] from an arbitrary predicate `can_attend(q_idx, k_idx) -> bool`.
    pub fn from_fn(
        q_len: usize,
        kv_len: usize,
        block_q: usize,
        block_k: usize,
        can_attend: impl Fn(usize, usize) -> bool,
    ) -> Result<Self> {
        if block_q == 0 || block_k == 0 {
            candle_core::bail!("BlockMask block_q and block_k must be > 0");
        }
        let q_blocks = q_len.div_ceil(block_q);
        let kv_blocks = kv_len.div_ceil(block_k);
        let mut tiles = Vec::with_capacity(q_blocks * kv_blocks);
        let mut empty_count = 0usize;
        let mut full_count = 0usize;
        let mut partial_count = 0usize;
        let mut row_has_key = vec![false; q_len];

        for qb in 0..q_blocks {
            let qs = qb * block_q;
            let ql = block_q.min(q_len - qs);
            for kb in 0..kv_blocks {
                let ks = kb * block_k;
                let kl = block_k.min(kv_len - ks);
                let mut allowed = 0usize;
                let mut blocked = Vec::with_capacity(ql * kl);
                for r in 0..ql {
                    for c in 0..kl {
                        let ok = can_attend(qs + r, ks + c);
                        if ok {
                            allowed += 1;
                            row_has_key[qs + r] = true;
                        }
                        blocked.push(u8::from(!ok));
                    }
                }
                let entry = if allowed == 0 {
                    empty_count += 1;
                    TileEntry::Empty
                } else if allowed == ql * kl {
                    full_count += 1;
                    TileEntry::Full
                } else {
                    partial_count += 1;
                    TileEntry::Partial { blocked, ql, kl }
                };
                tiles.push(entry);
            }
        }

        Ok(Self {
            q_len,
            kv_len,
            block_q,
            block_k,
            q_blocks,
            kv_blocks,
            tiles,
            empty_count,
            full_count,
            partial_count,
            row_has_key,
            device_cache: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Standard right-aligned causal mask (`k_idx <= q_idx + kv_len.saturating_sub(q_len)`).
    pub fn causal(q_len: usize, kv_len: usize, block_q: usize, block_k: usize) -> Result<Self> {
        let offset = kv_len.saturating_sub(q_len);
        Self::from_fn(q_len, kv_len, block_q, block_k, |q, k| k <= q + offset)
    }

    /// Sliding-window mask (causal or bidirectional), right-aligned when `kv_len > q_len`.
    pub fn sliding_window(
        q_len: usize,
        kv_len: usize,
        window_size: usize,
        causal: bool,
        block_q: usize,
        block_k: usize,
    ) -> Result<Self> {
        let offset = kv_len.saturating_sub(q_len);
        Self::from_fn(q_len, kv_len, block_q, block_k, |q, k| {
            let qp = q + offset;
            if causal {
                k <= qp && qp - k <= window_size
            } else {
                qp.abs_diff(k) <= window_size
            }
        })
    }

    /// Prefix-LM mask: bidirectional attention within `0..prefix_len`, causal afterwards.
    pub fn prefix_lm(
        seq_len: usize,
        prefix_len: usize,
        block_q: usize,
        block_k: usize,
    ) -> Result<Self> {
        Self::from_fn(seq_len, seq_len, block_q, block_k, |q, k| {
            k <= q || (q < prefix_len && k < prefix_len)
        })
    }

    /// Packed multi-document causal mask: query `q` attends to key `k` iff `k <= q` and
    /// `doc_ids[q] == doc_ids[k]`.
    pub fn document_causal(doc_ids: &[usize], block_q: usize, block_k: usize) -> Result<Self> {
        let n = doc_ids.len();
        Self::from_fn(n, n, block_q, block_k, |q, k| {
            k <= q && doc_ids[q] == doc_ids[k]
        })
    }

    /// StreamingLLM mask: causal attention to the first `sink_tokens` plus the most recent
    /// `window_size` tokens.
    pub fn streaming_llm(
        q_len: usize,
        kv_len: usize,
        sink_tokens: usize,
        window_size: usize,
        block_q: usize,
        block_k: usize,
    ) -> Result<Self> {
        let offset = kv_len.saturating_sub(q_len);
        Self::from_fn(q_len, kv_len, block_q, block_k, |q, k| {
            let qp = q + offset;
            k <= qp && (k < sink_tokens || qp - k <= window_size)
        })
    }

    pub fn q_len(&self) -> usize {
        self.q_len
    }

    pub fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub fn block_q(&self) -> usize {
        self.block_q
    }

    pub fn block_k(&self) -> usize {
        self.block_k
    }

    pub fn total_blocks(&self) -> usize {
        self.q_blocks * self.kv_blocks
    }

    pub fn empty_blocks(&self) -> usize {
        self.empty_count
    }

    pub fn full_blocks(&self) -> usize {
        self.full_count
    }

    pub fn partial_blocks(&self) -> usize {
        self.partial_count
    }

    pub fn active_blocks(&self) -> usize {
        self.full_count + self.partial_count
    }

    /// Fraction of tiles that are completely empty (`0.0` = dense, `1.0` = all masked).
    pub fn sparsity(&self) -> f64 {
        let total = self.total_blocks();
        if total == 0 {
            0.0
        } else {
            self.empty_count as f64 / total as f64
        }
    }

    /// Classification of tile `(qb, kb)`.
    pub fn tile_kind(&self, qb: usize, kb: usize) -> Option<TileKind> {
        if qb >= self.q_blocks || kb >= self.kv_blocks {
            return None;
        }
        Some(match &self.tiles[qb * self.kv_blocks + kb] {
            TileEntry::Empty => TileKind::Empty,
            TileEntry::Full => TileKind::Full,
            TileEntry::Partial { .. } => TileKind::Partial,
        })
    }

    fn tile_mask_tensor(&self, qb: usize, kb: usize, device: &Device) -> Result<Tensor> {
        let key = (device.location(), qb, kb);
        if let Ok(guard) = self.device_cache.read()
            && let Some(t) = guard.get(&key)
        {
            return Ok(t.clone());
        }
        let TileEntry::Partial { blocked, ql, kl } = &self.tiles[qb * self.kv_blocks + kb] else {
            candle_core::bail!("tile ({qb}, {kb}) is not partial");
        };
        let t = Tensor::from_vec(blocked.clone(), (1, 1, *ql, *kl), device)?;
        if let Ok(mut guard) = self.device_cache.write() {
            guard.insert(key, t.clone());
        }
        Ok(t)
    }
}

/// Score modification applied to each tile of scaled attention logits before masking & softmax.
pub trait ScoreMod: Send + Sync {
    /// Modify `scores` of shape `(b, heads, ql, kl)` corresponding to queries
    /// `q_start..q_start + ql` and keys `k_start..k_start + kl` inside a `(q_len, kv_len)` grid.
    fn modify(
        &self,
        scores: Tensor,
        q_start: usize,
        k_start: usize,
        q_len: usize,
        kv_len: usize,
    ) -> Result<Tensor>;
}

/// Identity score modifier (no-op).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopMod;

impl ScoreMod for NoopMod {
    fn modify(
        &self,
        scores: Tensor,
        _q_start: usize,
        _k_start: usize,
        _q_len: usize,
        _kv_len: usize,
    ) -> Result<Tensor> {
        Ok(scores)
    }
}

/// Gemma-2 logit soft-capping: `tanh(scores / cap) * cap`.
#[derive(Debug, Clone, Copy)]
pub struct SoftcapMod {
    pub cap: f64,
}

impl SoftcapMod {
    pub fn new(cap: f64) -> Self {
        Self { cap }
    }
}

impl ScoreMod for SoftcapMod {
    fn modify(
        &self,
        scores: Tensor,
        _q_start: usize,
        _k_start: usize,
        _q_len: usize,
        _kv_len: usize,
    ) -> Result<Tensor> {
        (scores / self.cap)?.tanh()? * self.cap
    }
}

/// Tile-local ALiBi linear bias: `-slope_h * |(q_pos + offset) - k_pos|`, computed per tile
/// without materializing the full `(heads, q_len, kv_len)` matrix.
#[derive(Debug, Clone)]
pub struct AlibiMod {
    slopes: Vec<f32>,
}

impl AlibiMod {
    pub fn new(heads: usize) -> Self {
        Self {
            slopes: alibi_slopes(heads),
        }
    }
}

impl ScoreMod for AlibiMod {
    fn modify(
        &self,
        scores: Tensor,
        q_start: usize,
        k_start: usize,
        q_len: usize,
        kv_len: usize,
    ) -> Result<Tensor> {
        let (_, heads, ql, kl) = scores.dims4()?;
        if heads != self.slopes.len() {
            candle_core::bail!(
                "AlibiMod configured for {} heads, got {heads}",
                self.slopes.len()
            );
        }
        let offset = kv_len.saturating_sub(q_len) as f32;
        let data: Vec<f32> = self
            .slopes
            .iter()
            .flat_map(|&s| {
                (q_start..q_start + ql).flat_map(move |r| {
                    (k_start..k_start + kl).map(move |c| -s * (r as f32 + offset - c as f32).abs())
                })
            })
            .collect();
        let bias = Tensor::from_vec(data, (1, heads, ql, kl), scores.device())?
            .to_dtype(scores.dtype())?;
        scores.broadcast_add(&bias)
    }
}

/// Compose two [`ScoreMod`]s sequentially: applies `self.0` then `self.1`.
#[derive(Debug, Clone, Copy)]
pub struct ChainMod<A, B>(pub A, pub B);

impl<A: ScoreMod, B: ScoreMod> ScoreMod for ChainMod<A, B> {
    fn modify(
        &self,
        scores: Tensor,
        q_start: usize,
        k_start: usize,
        q_len: usize,
        kv_len: usize,
    ) -> Result<Tensor> {
        let s = self.0.modify(scores, q_start, k_start, q_len, kv_len)?;
        self.1.modify(s, q_start, k_start, q_len, kv_len)
    }
}

/// Closure-backed custom [`ScoreMod`].
pub struct FnScoreMod<F>(pub F);

impl<F> ScoreMod for FnScoreMod<F>
where
    F: Fn(Tensor, usize, usize, usize, usize) -> Result<Tensor> + Send + Sync,
{
    fn modify(
        &self,
        scores: Tensor,
        q_start: usize,
        k_start: usize,
        q_len: usize,
        kv_len: usize,
    ) -> Result<Tensor> {
        (self.0)(scores, q_start, k_start, q_len, kv_len)
    }
}

/// Options for [`flex_attention`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FlexOptions {
    pub kv_repeat_layout: KvRepeatLayout,
    /// Softmax scale; `None` means `dim_head^-0.5`.
    pub scale: Option<f64>,
}

/// Block-sparse tiled online-softmax attention with programmable [`BlockMask`] and [`ScoreMod`].
///
/// * `q`: `(b, heads, q_len, dim_head)`
/// * `k`, `v`: `(b, kv_heads, kv_len, dim_head)`
///
/// Completely skips [`TileKind::Empty`] blocks, runs [`TileKind::Full`] blocks unmasked, and
/// accumulates online-softmax statistics in `F32` for `F16`/`BF16` inputs. Query rows with no
/// attendable keys output zeros cleanly.
pub fn flex_attention<M: ScoreMod>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &BlockMask,
    score_mod: &M,
    opts: &FlexOptions,
) -> Result<Tensor> {
    let (b, heads, i, d) = q.dims4()?;
    let (kb, kv_heads, j, kd) = k.dims4()?;
    let (vb, vkh, vj, dv) = v.dims4()?;
    if kb != b || vb != b || kv_heads != vkh || j != vj || kd != d {
        candle_core::bail!("flex_attention shape mismatch: q={q:?}, k={k:?}, v={v:?}");
    }
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        candle_core::bail!("heads ({heads}) must be a positive multiple of kv_heads ({kv_heads})");
    }
    if i != mask.q_len || j != mask.kv_len {
        candle_core::bail!(
            "flex_attention length ({i}, {j}) does not match BlockMask ({}, {})",
            mask.q_len,
            mask.kv_len
        );
    }
    if i == 0 {
        return Tensor::zeros((b, heads, 0, dv), q.dtype(), q.device());
    }

    let orig_dtype = q.dtype();
    let upcast = matches!(orig_dtype, DType::F16 | DType::BF16);
    let n_rep = heads / kv_heads;
    let k = repeat_kv_with_layout(k, n_rep, opts.kv_repeat_layout)?;
    let v = repeat_kv_with_layout(v, n_rep, opts.kv_repeat_layout)?;
    let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt());
    let q = (q * scale)?;

    let mut q_outs = Vec::with_capacity(mask.q_blocks);
    for qb in 0..mask.q_blocks {
        let qs = qb * mask.block_q;
        let ql = mask.block_q.min(i - qs);
        let qc = q.narrow(2, qs, ql)?;

        let mut acc: Option<Tensor> = None;
        let mut row_sum: Option<Tensor> = None;
        let mut row_max: Option<Tensor> = None;

        for kb in 0..mask.kv_blocks {
            let entry = &mask.tiles[qb * mask.kv_blocks + kb];
            if matches!(entry, TileEntry::Empty) {
                continue;
            }
            let ks = kb * mask.block_k;
            let kl = mask.block_k.min(j - ks);
            let kc = k.narrow(2, ks, kl)?;
            let vc = v.narrow(2, ks, kl)?;

            let mut sim = mm(&qc, &kc.t()?)?;
            if upcast {
                sim = sim.to_dtype(DType::F32)?;
            }
            sim = score_mod.modify(sim, qs, ks, i, j)?;
            if matches!(entry, TileEntry::Partial { .. }) {
                let tile_mask = mask.tile_mask_tensor(qb, kb, q.device())?;
                sim = masked_fill(&sim, &tile_mask, MASK_VALUE)?;
            }

            let block_max = sim.max_keepdim(D::Minus1)?;
            let new_max = match &row_max {
                Some(m) => m.maximum(&block_max)?,
                None => block_max,
            };
            let exp_sim = sim.broadcast_sub(&new_max)?.exp()?;
            let block_sum = exp_sim.sum_keepdim(D::Minus1)?;
            let vc_acc = if upcast { vc.to_dtype(DType::F32)? } else { vc };
            let block_out = mm(&exp_sim, &vc_acc)?;

            (acc, row_sum) = match (acc, row_sum, &row_max) {
                (Some(a), Some(s), Some(old_max)) => {
                    let correction = (old_max - &new_max)?.exp()?;
                    (
                        Some((a.broadcast_mul(&correction)? + block_out)?),
                        Some((s.broadcast_mul(&correction)? + block_sum)?),
                    )
                }
                _ => (Some(block_out), Some(block_sum)),
            };
            row_max = Some(new_max);
        }

        let mut out_chunk = match (acc, row_sum) {
            (Some(a), Some(s)) => a.broadcast_div(&s)?,
            _ => Tensor::zeros(
                (b, heads, ql, dv),
                if upcast { DType::F32 } else { orig_dtype },
                q.device(),
            )?,
        };
        // Zero any query rows in this block that had no attendable keys across all tiles.
        let any_unkept = (qs..qs + ql).any(|r| !mask.row_has_key[r]);
        if any_unkept {
            let keep: Vec<f32> = (qs..qs + ql)
                .map(|r| if mask.row_has_key[r] { 1.0 } else { 0.0 })
                .collect();
            let keep =
                Tensor::from_vec(keep, (1, 1, ql, 1), q.device())?.to_dtype(out_chunk.dtype())?;
            out_chunk = out_chunk.broadcast_mul(&keep)?;
        }
        q_outs.push(if upcast {
            out_chunk.to_dtype(orig_dtype)?
        } else {
            out_chunk
        });
    }

    Tensor::cat(&q_outs, 2)
}
