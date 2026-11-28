//! Reformer LSH attention (Kitaev et al., "Reformer: The Efficient Transformer"), following
//! lucidrains' `reformer-pytorch` (`LSHSelfAttention`). Queries and keys are shared; each of
//! `n_hashes` rounds hashes the vectors with a random rotation (angular LSH), sorts the sequence by
//! bucket, and attends within chunks of `bucket_size` plus the previous chunk. A token attends to
//! itself only when nothing else is available. Rounds are combined weighted by their softmax
//! normalisers. Inputs up to `full_attn_thres` tokens use exact shared-QK attention instead.
//!
//! The random rotations are drawn fresh on every call in PyTorch. Here they can be passed in
//! ([`LshSelfAttention::forward_with_rotations`]); otherwise they come from a seeded generator, so
//! a module gives the same output every call.
//!
//! Not ported: the duplicate-attention correction (`allow_duplicate_attention = False`, off by
//! default upstream), `rehash_each_round = False`, and local-attention heads.

use candle_core::{D, DType, Device, Result, Tensor};
use candle_nn::{Init, Linear, Module, VarBuilder, linear, linear_no_bias};

use crate::positional::{RotaryEmbedding, RotaryLayout};
use crate::utils::{MASK_VALUE, Rng, masked_fill, merge_heads, mm};

/// Logit for attending to oneself (lucidrains' `TOKEN_SELF_ATTN_VALUE`).
const TOKEN_SELF_ATTN_VALUE: f32 = -5e4;

#[derive(Debug, Clone)]
pub struct LshConfig {
    pub dim: usize,
    pub heads: usize,
    pub dim_head: usize,
    pub bucket_size: usize,
    pub n_hashes: usize,
    pub causal: bool,
    /// One rotation per (batch, head) instead of one shared rotation.
    pub random_rotations_per_head: bool,
    /// `false` masks keys from other buckets that share a chunk.
    pub attend_across_buckets: bool,
    /// Learned memory tokens appended to the sequence (`mem_kv`, `(1, m, dim)`).
    pub num_mem_kv: usize,
    /// A single value head shared by all heads.
    pub one_value_head: bool,
    /// Always use exact shared-QK attention.
    pub use_full_attn: bool,
    /// Use exact attention when `seq + num_mem_kv <= full_attn_thres` (defaults to `bucket_size`).
    pub full_attn_thres: Option<usize>,
    /// Interleaved rotary on the shared queries/keys (after hashing), as `ReformerLM` with
    /// `rotary_emb` passes it. Not used by the exact-attention path, as in PyTorch.
    pub rotary: bool,
    /// Seed for the hash rotations when none are passed.
    pub hash_seed: u64,
}

impl LshConfig {
    /// lucidrains defaults: `bucket_size = 64`, `n_hashes = 8`.
    pub fn new(dim: usize, heads: usize, dim_head: usize) -> Self {
        Self {
            dim,
            heads,
            dim_head,
            bucket_size: 64,
            n_hashes: 8,
            causal: false,
            random_rotations_per_head: false,
            attend_across_buckets: true,
            num_mem_kv: 0,
            one_value_head: false,
            use_full_attn: false,
            full_attn_thres: None,
            rotary: false,
            hash_seed: 0,
        }
    }
}

fn l2norm(t: &Tensor) -> Result<Tensor> {
    let n = t.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.maximum(1e-12)?;
    t.broadcast_div(&n)
}

/// `t` `(B, n, ...)` gathered along dim 1 at `idx` `(B, m)`.
fn gather_rows(t: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let (bsz, m) = idx.dims2()?;
    if t.rank() == 2 {
        return t.gather(idx, 1);
    }
    let d = t.dim(2)?;
    t.gather(
        &idx.unsqueeze(2)?.broadcast_as((bsz, m, d))?.contiguous()?,
        1,
    )
}

/// Each chunk followed by the previous one (wrapping): `(B, c, s, ...)` → `(B, c, 2s, ...)`.
fn look_one_back(x: &Tensor) -> Result<Tensor> {
    let c = x.dim(1)?;
    let prev = Tensor::cat(&[&x.narrow(1, c - 1, 1)?, &x.narrow(1, 0, c - 1)?], 1)?;
    Tensor::cat(&[x, &prev], 2)
}

fn u32_tensor(data: Vec<u32>, shape: (usize, usize), device: &Device) -> Result<Tensor> {
    Tensor::from_vec(data, shape, device)
}

#[derive(Debug, Clone)]
pub struct LshSelfAttention {
    cfg: LshConfig,
    toqk: Linear,
    tov: Linear,
    to_out: Linear,
    mem_kv: Option<Tensor>,
    rotary: Option<RotaryEmbedding>,
}

impl LshSelfAttention {
    pub fn new(cfg: LshConfig, vb: VarBuilder) -> Result<Self> {
        let inner = cfg.heads * cfg.dim_head;
        let v_dim = if cfg.one_value_head {
            cfg.dim_head
        } else {
            inner
        };
        Ok(Self {
            toqk: linear_no_bias(cfg.dim, inner, vb.pp("toqk"))?,
            tov: linear_no_bias(cfg.dim, v_dim, vb.pp("tov"))?,
            to_out: linear(inner, cfg.dim, vb.pp("to_out"))?,
            mem_kv: (cfg.num_mem_kv > 0)
                .then(|| {
                    vb.get_with_hints(
                        (1, cfg.num_mem_kv, cfg.dim),
                        "mem_kv",
                        Init::Randn {
                            mean: 0.0,
                            stdev: 1.0,
                        },
                    )
                })
                .transpose()?,
            rotary: cfg
                .rotary
                .then(|| {
                    RotaryEmbedding::with_layout(
                        cfg.dim_head,
                        10_000.0,
                        RotaryLayout::Interleaved,
                        vb.device(),
                    )
                })
                .transpose()?,
            cfg,
        })
    }

    /// Shape of the hash rotations for a batch of `b` and a sequence (with memory) of `kv_len`:
    /// `(1 or b * heads, dim_head, n_hashes, n_buckets / 2)`.
    pub fn rotations_shape(&self, b: usize, kv_len: usize) -> (usize, usize, usize, usize) {
        let rb = if self.cfg.random_rotations_per_head {
            b * self.cfg.heads
        } else {
            1
        };
        let n_buckets = kv_len / self.cfg.bucket_size;
        (rb, self.cfg.dim_head, self.cfg.n_hashes, n_buckets / 2)
    }

    /// Like [`SelfAttention::forward`](crate::SelfAttention::forward) with explicit hash rotations
    /// (see [`Self::rotations_shape`]); ignored by the exact-attention path.
    pub fn forward_with_rotations(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        rotations: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let (h, dh, m) = (self.cfg.heads, self.cfg.dim_head, self.cfg.num_mem_kv);
        let x = match &self.mem_kv {
            Some(mem) => Tensor::cat(&[x, &mem.broadcast_as((b, m, self.cfg.dim))?], 1)?,
            None => x.clone(),
        };
        let kv_len = t + m;
        let bh = b * h;
        let heads = |p: &Tensor| -> Result<Tensor> {
            p.reshape((b, kv_len, h, dh))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((bh, kv_len, dh))
        };
        let qk = heads(&self.toqk.forward(&x)?)?;
        let v = self.tov.forward(&x)?;
        let v = if self.cfg.one_value_head {
            Tensor::cat(&vec![&v; h], D::Minus1)?
        } else {
            v
        };
        let v = heads(&v)?;
        // (bh, kv_len) keep-mask; memory slots are always kept.
        let mask = mask
            .map(|mk| -> Result<Tensor> {
                let mk = mk.to_dtype(DType::F32)?;
                let mk = if m > 0 {
                    Tensor::cat(&[&mk, &Tensor::ones((b, m), DType::F32, x.device())?], 1)?
                } else {
                    mk
                };
                mk.unsqueeze(1)?
                    .broadcast_as((b, h, kv_len))?
                    .reshape((bh, kv_len))
            })
            .transpose()?;

        let full = self.cfg.use_full_attn
            || kv_len <= self.cfg.full_attn_thres.unwrap_or(self.cfg.bucket_size);
        let out = if full {
            self.full_attention(&qk, &v, t, mask.as_ref())?
        } else {
            let owned;
            let rotations = match rotations {
                Some(r) => r,
                None => {
                    let shape = self.rotations_shape(b, kv_len);
                    let n = shape.0 * shape.1 * shape.2 * shape.3;
                    owned = Rng::new(self.cfg.hash_seed)
                        .normal_tensor(1, n, x.device())?
                        .reshape(shape)?;
                    &owned
                }
            };
            self.lsh_attention(&qk, &v, t, mask.as_ref(), rotations)?
        };
        self.to_out
            .forward(&merge_heads(&out.reshape((b, h, t, dh))?)?)
    }

    /// Exact shared-QK attention (`FullQKAttention`).
    fn full_attention(
        &self,
        qk: &Tensor,
        v: &Tensor,
        t: usize,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (_, kv_len, d) = qk.dims3()?;
        let q = qk.narrow(1, 0, t)?;
        let k = l2norm(qk)?;
        let mut dot = (mm(&q, &k.t()?)? * (d as f64).powf(-0.5))?;
        let device = qk.device();
        let cond = |f: &dyn Fn(usize, usize) -> bool| -> Result<Tensor> {
            let data: Vec<u8> = (0..t)
                .flat_map(|i| (0..kv_len).map(move |j| (i, j)))
                .map(|(i, j)| u8::from(f(i, j)))
                .collect();
            Tensor::from_vec(data, (1, t, kv_len), device)
        };
        dot = masked_fill(&dot, &cond(&|i, j| i == j)?, TOKEN_SELF_ATTN_VALUE)?;
        if let Some(mk) = mask {
            let keep = mk
                .narrow(1, 0, t)?
                .unsqueeze(2)?
                .broadcast_mul(&mk.unsqueeze(1)?)?;
            dot = masked_fill(&dot, &keep.eq(0f64)?, MASK_VALUE)?;
        }
        if self.cfg.causal {
            dot = masked_fill(&dot, &cond(&|i, j| j < t && j > i)?, MASK_VALUE)?;
        }
        let attn = candle_nn::ops::softmax_last_dim(&dot.contiguous()?)?;
        mm(&attn, v)
    }

    fn lsh_attention(
        &self,
        qk: &Tensor,
        v: &Tensor,
        query_len: usize,
        mask: Option<&Tensor>,
        rotations: &Tensor,
    ) -> Result<Tensor> {
        let (bsz, seqlen, dim) = qk.dims3()?;
        let bucket_size = self.cfg.bucket_size;
        if !seqlen.is_multiple_of(bucket_size * 2) {
            candle_core::bail!(
                "sequence length {seqlen} (with memory) must be divisible by 2 * bucket_size"
            );
        }
        let n_hashes = self.cfg.n_hashes;
        let n_buckets = seqlen / bucket_size;
        let device = qk.device();

        // Hash: argmax over [xR, -xR] per round. `rotations`: (rb, dim, n_hashes, n_buckets / 2).
        let half = n_buckets / 2;
        let rot = rotations.reshape((rotations.dim(0)?, dim, n_hashes * half))?;
        let rot = if rot.dim(0)? == 1 {
            rot.broadcast_as((bsz, dim, n_hashes * half))?
        } else {
            rot
        };
        let rotated = mm(qk, &rot.contiguous()?)?
            .reshape((bsz, seqlen, n_hashes, half))?
            .transpose(1, 2)?;
        let rotated = Tensor::cat(&[&rotated, &rotated.neg()?], D::Minus1)?;
        let buckets: Vec<Vec<Vec<u32>>> = rotated.contiguous()?.argmax(D::Minus1)?.to_vec3()?;

        // Sort by (bucket with per-round offset, position).
        let total = n_hashes * seqlen;
        let (mut st, mut undo, mut sbuckets) = (
            Vec::with_capacity(bsz * total),
            vec![0u32; bsz * total],
            Vec::new(),
        );
        for (row, rb) in buckets.iter().enumerate() {
            let keys: Vec<usize> = (0..total)
                .map(|i| {
                    let (r, pos) = (i / seqlen, i % seqlen);
                    seqlen * (rb[r][pos] as usize + r * n_buckets) + pos
                })
                .collect();
            let mut order: Vec<usize> = (0..total).collect();
            order.sort_by_key(|&i| keys[i]);
            for (rank, &i) in order.iter().enumerate() {
                st.push((i % seqlen) as u32);
                undo[row * total + i] = rank as u32;
                sbuckets.push((keys[i] / seqlen) as u32);
            }
        }
        let st = u32_tensor(st, (bsz, total), device)?;
        let undo = u32_tensor(undo, (bsz, total), device)?;

        let qk = match &self.rotary {
            Some(r) => {
                let rotated = r.rotate(&qk.narrow(1, 0, query_len)?, 0)?;
                Tensor::cat(
                    &[&rotated, &qk.narrow(1, query_len, seqlen - query_len)?],
                    1,
                )?
            }
            None => qk.clone(),
        };
        let chunks = n_hashes * n_buckets;
        let sqk = gather_rows(&qk, &st)?.reshape((bsz, chunks, bucket_size, dim))?;
        let sv = gather_rows(v, &st)?.reshape((bsz, chunks, bucket_size, dim))?;
        let bq_t = st.reshape((bsz, chunks, bucket_size))?;
        let bkv_t = look_one_back(&bq_t)?;
        let bk = look_one_back(&l2norm(&sqk)?)?;
        let bv = look_one_back(&sv)?;

        let flat = |t: &Tensor| -> Result<Tensor> {
            let (a, c, s, s2) = t.dims4()?;
            t.reshape((a * c, s, s2))
        };
        let mut dots = (mm(&flat(&sqk)?, &flat(&bk)?.t()?)? * (dim as f64).powf(-0.5))?
            .reshape((bsz, chunks, bucket_size, 2 * bucket_size))?;
        let qi = bq_t.unsqueeze(3)?;
        let ki = bkv_t.unsqueeze(2)?;
        if let Some(mk) = mask {
            let mq = gather_rows(mk, &st)?.reshape((bsz, chunks, bucket_size))?;
            let mkv = look_one_back(&mq)?;
            let keep = mq.unsqueeze(3)?.broadcast_mul(&mkv.unsqueeze(2)?)?;
            dots = masked_fill(&dots, &keep.eq(0f64)?, MASK_VALUE)?;
        }
        if self.cfg.causal {
            let mut future = qi.broadcast_lt(&ki)?;
            if seqlen > query_len {
                // Memory slots (positions >= query_len) stay visible.
                let real = ki.lt(query_len as u32)?;
                future = future.broadcast_mul(&real)?;
            }
            dots = masked_fill(&dots, &future, MASK_VALUE)?;
        }
        dots = masked_fill(&dots, &qi.broadcast_eq(&ki)?, TOKEN_SELF_ATTN_VALUE)?;
        if !self.cfg.attend_across_buckets {
            let sb =
                u32_tensor(sbuckets, (bsz, total), device)?.reshape((bsz, chunks, bucket_size))?;
            let other = sb
                .unsqueeze(3)?
                .broadcast_ne(&look_one_back(&sb)?.unsqueeze(2)?)?;
            dots = masked_fill(&dots, &other, MASK_VALUE)?;
        }

        // Softmax with its log-normaliser, then unsort and combine the rounds.
        let max = dots.max_keepdim(D::Minus1)?;
        let lse = (dots
            .broadcast_sub(&max)?
            .exp()?
            .sum_keepdim(D::Minus1)?
            .log()?
            + &max)?;
        let attn = dots.broadcast_sub(&lse)?.exp()?;
        let bo = mm(&flat(&attn)?, &flat(&bv)?)?.reshape((bsz, total, dim))?;
        let o = gather_rows(&bo, &undo)?.reshape((bsz, n_hashes, seqlen, dim))?;
        let logits =
            gather_rows(&lse.reshape((bsz, total))?, &undo)?.reshape((bsz, n_hashes, seqlen, 1))?;
        let (o, logits) = (o.narrow(2, 0, query_len)?, logits.narrow(2, 0, query_len)?);
        // `exp(logits - logsumexp(logits))` as in PyTorch (not a max-shifted softmax): for masked
        // queries whose only logit is the self value (-5e4), the rounding of the logsumexp at that
        // magnitude makes the weights sum to slightly more than one, and this reproduces it.
        let lmax = logits.max_keepdim(1)?;
        let llse = (logits.broadcast_sub(&lmax)?.exp()?.sum_keepdim(1)?.log()? + &lmax)?;
        let probs = logits.broadcast_sub(&llse)?.exp()?;
        o.broadcast_mul(&probs)?.sum(1)
    }
}

impl crate::SelfAttention for LshSelfAttention {
    /// `x` `(b, n, dim)`; `n + num_mem_kv` must be a multiple of `2 * bucket_size` for LSH.
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        self.forward_with_rotations(x, mask, None)
    }
}
