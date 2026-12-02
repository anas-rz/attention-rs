# Production serving & kernels

Beyond research ports, `attention-rs` provides the serving primitives, kernel dispatch,
mixed-precision paths, and cache structures required for real-world LLM, vision, and multimodal
deployment in Rust.

## Hardware backends & dispatch

Every call to `mha::attend` and `mha::Attention` routes through `backend::AttentionBackend`
(configured via `AttentionConfig::backend` or `AttendOptions::backend`):

| Backend | Cargo feature | When `AttentionBackend::Auto` picks it |
|---|---|---|
| `FlashAttn` | `flash-attn` (implies `cuda`) | CUDA device, `F16`/`BF16`, head dim `<= 256` (multiple of 8), MHA or contiguous GQA |
| `MetalSdpa` | `metal` | Apple Metal device, `F16`/`BF16`/`F32`, supported head dim, inference (`!track_op`) |
| `FlashDecoding` | *(built-in)* | Short query (`q_len <= 4`), long context (`kv_len >= 1024`) when hardware SDPA isn't active |
| `Chunked` | *(built-in)* | Explicit selection (`AttentionBackend::Chunked { q_bucket, k_bucket }`) |
| `Eager` | *(built-in)* | Default reference path & exotic x-transformers options (talking heads, sparse top-k, dropout) |

Enable hardware acceleration in `Cargo.toml`:

```toml
[dependencies]
attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["metal", "accelerate"] }
# Or on NVIDIA GPUs:
# attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["flash-attn"] }
# Or on Intel CPUs:
# attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["mkl"] }
```

Use `backend::resolve_backend(&q, &k, mask, bias, &opts)` to inspect which concrete kernel `Auto`
will run for a given configuration.

## HuggingFace / Llama compatibility & RoPE scaling

`AttentionConfig::huggingface(dim, heads, dim_head)` configures causal attention with:

- `KvRepeatLayout::Contiguous` (query head `i` reads KV head `i / n_rep`, matching Llama, Mistral,
  Qwen, and Gemma rather than x-transformers' interleaved `i % kv_heads`);
- full-head `RotaryLayout::HalfSplit` RoPE;
- configurable base `rotary_theta` (e.g. `500_000.0` for Llama 3, `1_000_000.0` for Qwen 2.5) and
  long-context `RopeScaling` (`Linear`, `Ntk`, `Yarn` with automatic `mscale`, and `Llama3` smooth
  wavelength scaling).

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::BF16, &dev);

let attn = Attention::new(
    AttentionConfig::huggingface(4096, 32, 128)
        .kv_heads(8)
        .rotary_theta(500_000.0)
        .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
    vb.pp("self_attn"),
)?;
```

For vision and multimodal grids (ViT, DiT, Qwen-VL), `positional::RotaryEmbedding2D` encodes row
and column coordinates independently with exact 2D relative-position invariance.

## Incremental KV caching (`CachedAttention`)

Modules that support autoregressive decoding implement `cache::CachedAttention`:

```rust
let mut cache = attn.new_cache(2048)?;                // pre-allocated in-place KvCache
let prefill = attn.forward_cached(&prompt, None, &mut cache)?;
let step1   = attn.forward_cached(&tok1,   None, &mut cache)?; // zero-copy slice_set update
cache.reset();                                         // reuse buffers for the next request
```

Five cache types cover every serving regime:

| Cache | Module(s) | Memory | Highlights |
|---|---|---|---|
| `KvCache` | `mha::Attention`, `DifferentialAttention` | `O(n · kvh · d)` | Pre-allocated in-place `slice_set`; `0` = dynamic growth; reusable `reset()` |
| `SlidingWindowCache` | `LocalMHA`, `Attention::forward_cached_sliding` | `O((W + S) · kvh · d)` | Bounded sliding window + optional StreamingLLM pinned sink tokens (`with_sinks`) |
| `MlaCache` | `Attention::forward_cached_mla` | `O(n · d_latent)` | Caches only low-rank `c_kv` (+ decoupled RoPE keys); **zero-decompression matrix absorption** of `W_K` & `W_V` |
| `QuantizedKvCache` | `Attention::forward_cached_quantized` | `~4×` smaller than `F32` | Symmetric per-token, per-head INT8 (`U8` + `F32` scale) |
| `RecurrentCache` / `GatedDeltaCache` | `LinearAttention`, `PerformerAttention`, `TaylorSeriesLinearAttn`, `GatedDeltaNet` | `O(h · d²)` | Constant memory regardless of sequence length; `O(d²)` single-token decode |

## PagedAttention & prefix sharing

For continuous-batching servers, `paged::PagedKvPool` manages fixed-size physical KV blocks
`(num_blocks, kv_heads, block_size, dim_head)` and `paged::paged_attention` attends across
variable-length sequences with non-contiguous block tables:

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};

let dev = Device::Cpu;
let mut pool = PagedKvPool::new(128, 8, 16, 64, DType::BF16, &dev)?;
let mut req_a = BlockTable::new();
pool.append(&mut req_a, &k_prompt, &v_prompt)?;

// Zero-copy copy-on-write fork for shared system prompts:
let mut req_b = pool.fork_sequence(&req_a)?;
pool.append(&mut req_a, &k_a_tok, &v_a_tok)?;
pool.append(&mut req_b, &k_b_tok, &v_b_tok)?;

let out = paged_attention(&q_batch, &pool, &[&req_a, &req_b], &PagedAttentionOptions {
    causal: true,
    kv_repeat_layout: KvRepeatLayout::Contiguous,
    ..Default::default()
})?;
```

## Variable-length packed sequences (`varlen`)

`varlen::varlen_scaled_dot_product_attention` runs packed `(total_tokens, heads, dim_head)`
tensors with cumulative offsets `cu_seqlens_q` / `cu_seqlens_k`, eliminating padding FLOPs and
guaranteeing zero cross-document leakage. When built with `--features flash-attn`, CUDA
`F16`/`BF16` calls automatically dispatch to `candle_flash_attn::flash_attn_varlen`. Use
`pack_sequences` and `unpack_sequences` to convert right-padded batches to and from packed layout.

## Programmable block-sparse FlexAttention

`flex::flex_attention` pairs a precomputed `BlockMask` (classifying tiles as **Empty** to skip,
**Full** to run unmasked, or **Partial** with cached tile masks) with composable `ScoreMod`s
(`NoopMod`, `SoftcapMod`, tile-local `AlibiMod`, `ChainMod`, or custom `FnScoreMod`):

```rust
use attention_rs::prelude::*;

let mask = BlockMask::document_causal(&doc_ids, 64, 64)?;
let mods = ChainMod(AlibiMod::new(heads), SoftcapMod::new(50.0));
let out = flex_attention(&q, &k, &v, &mask, &mods, &FlexOptions {
    kv_repeat_layout: KvRepeatLayout::Contiguous,
    scale: None,
})?;
```

Built-in masks include `BlockMask::causal`, `sliding_window`, `prefix_lm`, `document_causal`,
`streaming_llm`, and arbitrary `BlockMask::from_fn`.

## Zero-copy `MmapBundle`, mixed precision & training

- **Memory-mapped loading:** `bundle::MmapBundle::open` reads only the safetensors JSON header for
  the config and maps weight payloads lazily via `MmapedSafetensors`, avoiding loading multi-GB
  checkpoints into heap RAM. Both `Bundle` and `MmapBundle` expose `self_attention_with_dtype`
  for loading directly into `F16` or `BF16`.
- **Mixed precision (`F16` / `BF16`):** Softmax, online-softmax tiles, L2 norms, and recurrent
  accumulators upcast to `F32` internally and clamp mask sentinels safely for `F16` (`-65504.0`).
- **Training & autograd:** `softmax_last_dim_f32` automatically switches to differentiable softmax
  whenever Candle's autograd is tracking ops (`x.track_op()`), so every attention module supports
  `backward()`. Use `AttentionConfig::dropout(p)` and `Attention::forward_train(..., true)` to
  enable attention dropout during training.
