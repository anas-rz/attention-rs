//! PagedAttention (Kwon et al., vLLM) for non-contiguous KV-cache serving and continuous batching.
//!
//! Instead of reserving one contiguous `(max_seq_len, dim_head)` buffer per request, physical KV
//! memory is divided into fixed-size blocks `(num_blocks, kv_heads, block_size, dim_head)`. Each
//! sequence maps logical token positions to physical block IDs via a block table, eliminating
//! internal fragmentation and enabling zero-copy prefix sharing across requests.

use candle_core::{DType, Device, Result, Tensor};

use crate::positional::alibi_bias;
use crate::utils::{
    KvRepeatLayout, MASK_VALUE, causal_mask, masked_fill, mm, repeat_kv_with_layout,
    softmax_last_dim_f32,
};

/// Options for [`paged_attention`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PagedAttentionOptions {
    pub causal: bool,
    pub kv_repeat_layout: KvRepeatLayout,
    /// Softmax temperature; `None` means `dim_head^-0.5`.
    pub scale: Option<f64>,
    /// Optional Gemma-2 logit soft-clamping.
    pub logit_softclamp: Option<f64>,
    /// Apply ALiBi slopes inside each sequence.
    pub alibi: bool,
}

/// Per-sequence logical-to-physical block mapping.
#[derive(Debug, Clone, Default)]
pub struct BlockTable {
    blocks: Vec<usize>,
    seq_len: usize,
}

impl BlockTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn blocks(&self) -> &[usize] {
        &self.blocks
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn is_empty(&self) -> bool {
        self.seq_len == 0
    }
}

/// Physical KV block pool with a free-block allocator and reference counts for prefix sharing.
#[derive(Debug, Clone)]
pub struct PagedKvPool {
    k_pool: Tensor,
    v_pool: Tensor,
    num_blocks: usize,
    kv_heads: usize,
    block_size: usize,
    dim_head: usize,
    ref_counts: Vec<usize>,
    free_list: Vec<usize>,
}

impl PagedKvPool {
    /// Allocate a physical pool of `num_blocks` blocks, each holding `block_size` tokens.
    pub fn new(
        num_blocks: usize,
        kv_heads: usize,
        block_size: usize,
        dim_head: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if num_blocks == 0 || kv_heads == 0 || block_size == 0 || dim_head == 0 {
            candle_core::bail!(
                "PagedKvPool dimensions must be > 0 (got blocks={num_blocks}, kv_heads={kv_heads}, block_size={block_size}, dim_head={dim_head})"
            );
        }
        let shape = (num_blocks, kv_heads, block_size, dim_head);
        let k_pool = Tensor::zeros(shape, dtype, device)?;
        let v_pool = Tensor::zeros(shape, dtype, device)?;
        let free_list = (0..num_blocks).rev().collect();
        Ok(Self {
            k_pool,
            v_pool,
            num_blocks,
            kv_heads,
            block_size,
            dim_head,
            ref_counts: vec![0; num_blocks],
            free_list,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn free_block_count(&self) -> usize {
        self.free_list.len()
    }

    pub fn used_block_count(&self) -> usize {
        self.num_blocks - self.free_list.len()
    }

    pub fn k_pool(&self) -> &Tensor {
        &self.k_pool
    }

    pub fn v_pool(&self) -> &Tensor {
        &self.v_pool
    }

    fn alloc_block(&mut self) -> Result<usize> {
        let Some(id) = self.free_list.pop() else {
            candle_core::bail!("PagedKvPool out of free physical blocks");
        };
        self.ref_counts[id] = 1;
        Ok(id)
    }

    /// Release all physical blocks owned by `table` (decrementing ref counts; returning blocks
    /// with count 0 to the free list) and reset `table`.
    pub fn free_sequence(&mut self, table: &mut BlockTable) {
        for id in table.blocks.drain(..) {
            if let Some(rc) = self.ref_counts.get_mut(id)
                && *rc > 0
            {
                *rc -= 1;
                if *rc == 0 {
                    self.free_list.push(id);
                }
            }
        }
        table.seq_len = 0;
    }

    /// Fork a sequence's full prefix blocks zero-copy (copy-on-write prefix sharing).
    ///
    /// Full blocks are shared by incrementing their reference counts; any partially filled tail
    /// block is copied into a fresh block so subsequent appends to either sequence stay isolated.
    pub fn fork_sequence(&mut self, src: &BlockTable) -> Result<BlockTable> {
        let mut forked = BlockTable {
            blocks: Vec::with_capacity(src.blocks.len()),
            seq_len: src.seq_len,
        };
        let full_blocks = src.seq_len / self.block_size;
        for (idx, &blk) in src.blocks.iter().enumerate() {
            if idx < full_blocks {
                self.ref_counts[blk] += 1;
                forked.blocks.push(blk);
            } else {
                let copy_id = self.alloc_block()?;
                let k_src = self.k_pool.narrow(0, blk, 1)?.copy()?;
                let v_src = self.v_pool.narrow(0, blk, 1)?.copy()?;
                self.k_pool.slice_set(&k_src, 0, copy_id)?;
                self.v_pool.slice_set(&v_src, 0, copy_id)?;
                forked.blocks.push(copy_id);
            }
        }
        Ok(forked)
    }

    /// Append a chunk of `k`, `v` of shape `(1, kv_heads, n, dim_head)` (or `(kv_heads, n, dim_head)`)
    /// for one sequence into the physical pool, allocating blocks on demand.
    pub fn append(&mut self, table: &mut BlockTable, k: &Tensor, v: &Tensor) -> Result<()> {
        let (k, v) = if k.rank() == 4 {
            if k.dim(0)? != 1 || v.dim(0)? != 1 {
                candle_core::bail!("PagedKvPool::append expects batch size 1 per sequence");
            }
            (k.squeeze(0)?, v.squeeze(0)?)
        } else {
            (k.clone(), v.clone())
        };
        let (kh, n, d) = k.dims3()?;
        let (vh, vn, vd) = v.dims3()?;
        if kh != self.kv_heads
            || vh != self.kv_heads
            || d != self.dim_head
            || vd != self.dim_head
            || vn != n
        {
            candle_core::bail!(
                "PagedKvPool::append shape mismatch: pool expects ({}, _, {}), got k={k:?}, v={v:?}",
                self.kv_heads,
                self.dim_head
            );
        }

        let mut written = 0usize;
        while written < n {
            let logical_pos = table.seq_len;
            let block_idx = logical_pos / self.block_size;
            let slot_offset = logical_pos % self.block_size;
            if block_idx == table.blocks.len() {
                let new_blk = self.alloc_block()?;
                table.blocks.push(new_blk);
            } else if self.ref_counts[table.blocks[block_idx]] > 1 {
                // Copy-on-write before mutating a shared block.
                let old_blk = table.blocks[block_idx];
                let new_blk = self.alloc_block()?;
                let k_src = self.k_pool.narrow(0, old_blk, 1)?.copy()?;
                let v_src = self.v_pool.narrow(0, old_blk, 1)?.copy()?;
                self.k_pool.slice_set(&k_src, 0, new_blk)?;
                self.v_pool.slice_set(&v_src, 0, new_blk)?;
                self.ref_counts[old_blk] -= 1;
                table.blocks[block_idx] = new_blk;
            }
            let phys_blk = table.blocks[block_idx];
            let take = (self.block_size - slot_offset).min(n - written);
            let k_chunk = k.narrow(1, written, take)?.unsqueeze(0)?.contiguous()?;
            let v_chunk = v.narrow(1, written, take)?.unsqueeze(0)?.contiguous()?;
            // Write into physical block `phys_blk` at slot `slot_offset..slot_offset + take`.
            let k_blk_view = self.k_pool.narrow(0, phys_blk, 1)?;
            let v_blk_view = self.v_pool.narrow(0, phys_blk, 1)?;
            k_blk_view.slice_set(&k_chunk, 2, slot_offset)?;
            v_blk_view.slice_set(&v_chunk, 2, slot_offset)?;
            table.seq_len += take;
            written += take;
        }
        Ok(())
    }

    /// Gather logical keys and values `(1, kv_heads, seq_len, dim_head)` for one sequence.
    pub fn gather_kv(&self, table: &BlockTable) -> Result<(Tensor, Tensor)> {
        if table.seq_len == 0 {
            let empty = Tensor::zeros(
                (1, self.kv_heads, 0, self.dim_head),
                self.k_pool.dtype(),
                self.k_pool.device(),
            )?;
            return Ok((empty.clone(), empty));
        }
        let mut ks = Vec::with_capacity(table.blocks.len());
        let mut vs = Vec::with_capacity(table.blocks.len());
        let mut rem = table.seq_len;
        for &blk in &table.blocks {
            let take = rem.min(self.block_size);
            if take == 0 {
                break;
            }
            ks.push(self.k_pool.narrow(0, blk, 1)?.narrow(2, 0, take)?);
            vs.push(self.v_pool.narrow(0, blk, 1)?.narrow(2, 0, take)?);
            rem -= take;
        }
        Ok((Tensor::cat(&ks, 2)?, Tensor::cat(&vs, 2)?))
    }
}

/// Batched PagedAttention across `num_seqs` sequences backed by one shared [`PagedKvPool`].
///
/// * `q`: `(num_seqs, heads, q_len, dim_head)` (typically `q_len = 1` during decode, or `> 1` for
///   chunked prefill / speculative verification)
/// * `tables`: slice of length `num_seqs` giving each request's [`BlockTable`]
///
/// Returns `(num_seqs, heads, q_len, dim_head)`.
pub fn paged_attention(
    q: &Tensor,
    pool: &PagedKvPool,
    tables: &[&BlockTable],
    opts: &PagedAttentionOptions,
) -> Result<Tensor> {
    let (num_seqs, heads, q_len, d) = q.dims4()?;
    if num_seqs != tables.len() {
        candle_core::bail!(
            "paged_attention batch size ({num_seqs}) does not match tables len ({})",
            tables.len()
        );
    }
    if d != pool.dim_head {
        candle_core::bail!(
            "paged_attention head dim ({d}) does not match pool dim_head ({})",
            pool.dim_head
        );
    }
    if heads == 0 || !heads.is_multiple_of(pool.kv_heads) {
        candle_core::bail!(
            "heads ({heads}) must be a positive multiple of pool kv_heads ({})",
            pool.kv_heads
        );
    }
    if num_seqs == 0 {
        return Tensor::zeros((0, heads, q_len, d), q.dtype(), q.device());
    }

    let n_rep = heads / pool.kv_heads;
    let scale = opts.scale.unwrap_or(1.0 / (d as f64).sqrt());
    let mut outs = Vec::with_capacity(num_seqs);

    for (s, table) in tables.iter().enumerate() {
        let qs = q.narrow(0, s, 1)?; // (1, heads, q_len, d)
        let (ks, vs) = pool.gather_kv(table)?; // (1, kv_heads, ctx_len, d)
        let ctx_len = ks.dim(2)?;
        if ctx_len == 0 {
            outs.push(Tensor::zeros((1, heads, q_len, d), q.dtype(), q.device())?);
            continue;
        }
        let ks = repeat_kv_with_layout(&ks, n_rep, opts.kv_repeat_layout)?;
        let vs = repeat_kv_with_layout(&vs, n_rep, opts.kv_repeat_layout)?;
        let mut sim = (mm(&qs, &ks.t()?)? * scale)?;
        if opts.alibi {
            let bias = alibi_bias(heads, q_len, ctx_len, q.device())?
                .to_dtype(sim.dtype())?
                .unsqueeze(0)?;
            sim = sim.broadcast_add(&bias)?;
        }
        if let Some(cap) = opts.logit_softclamp {
            sim = ((sim / cap)?.tanh()? * cap)?;
        }
        if opts.causal {
            sim = masked_fill(&sim, &causal_mask(q_len, ctx_len, q.device())?, MASK_VALUE)?;
        }
        let attn = softmax_last_dim_f32(&sim)?;
        outs.push(mm(&attn, &vs)?);
    }

    Tensor::cat(&outs, 0)
}
