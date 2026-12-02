# attention-rs

**Production-grade attention mechanisms in pure Rust on [candle](https://github.com/huggingface/candle) — verified to `~1e-7` against PyTorch.**

| **38+** architectures | **124 / 124** PyTorch parity | **170** passing tests | **~14× faster** causal linear CPU | **42** interactive offline visuals |
| :---: | :---: | :---: | :---: | :---: |
| Exact, frontier, sparse, recurrent, vision & AlphaFold2 | `max \|rust − torch\| ~ 1e-7` relative ([parity log](parity-log.md)) | Causality, masks, caches, `F16`/`BF16`, finite-diff autograd ([testing](testing.md)) | `160.9 ms` vs `2,237.2 ms` at `n = 4096` ([benchmarks](benchmarks.md)) | Pure JS/SVG lab, zero install ([explorer](visualizer.md)) |

!!! tip "Try it free in 10 seconds — no install, works 100% offline"

    Not sure whether you need **DeepSeek MLA**, **Differential Attention**, **Gated DeltaNet**,
    **FlexAttention**, or **Native Sparse Attention**? Jump straight into the
    **[Attention explorer](visualizer.md)** across all **42 mechanisms**, browse the
    **[Real-world model atlas](models.md)** (28 models incl. **Amazon Ergo 1.1T, DeepSeek-V3/R1,
    Llama 3.1/4, Qwen3-Next, Gemma 3, gpt-oss, FLUX.1, AlphaFold2**), or drag-and-drop your own
    Text/Image/Audio/Video/Multimodal Transformer in the
    **[AutoTransformer Studio](studio.md)** and export a 1-click Google Colab notebook!

## Why teams use `attention-rs`

| Without `attention-rs` | With `attention-rs` |
|---|---|
| Ship a 2–4 GB Python/PyTorch runtime or maintain brittle hand-rolled ops | **Single native Rust binary** (`default-features = false` depends *only* on `candle-core` + `candle-nn`) |
| Hunt down silent GQA head-order, RoPE layout, and `F16` `-1e9` NaN bugs | **124/124 PyTorch parity fixtures**, explicit `AttentionConfig::huggingface`, `F32`-accumulated softmax/norms, zero library `unwrap()` panics |
| Build KV caches, sliding windows, INT8 KV, MLA absorption, and PagedAttention from scratch | **5 drop-in caches** (`KvCache`, `SlidingWindowCache` + sinks, zero-decompression `MlaCache`, INT8 `QuantizedKvCache`, `RecurrentCache`) + COW `PagedKvPool` + ragged `varlen` |
| Pick between research architectures *or* modern kernels | **38+ mechanisms** + **FlexAttention** (`BlockMask` + `ScoreMod`), **CUDA FlashAttention-2**, **Apple Metal SDPA**, and **split-K FlashDecoding** |
| Naive `O(n²)` causal linear scans & unverified `backward()` passes | **Chunkwise parallel causal scan** (**86.6×** faster than earlier Rust) + **central finite-difference autograd tests** across 8 core modules |

!!! note "Radical honesty first"

    Every deliberate divergence from upstream PyTorch — including bugs we fixed vs. bugs reproduced
    so trained checkpoints still load — is documented in [Differences from PyTorch](deviations.md).
    Likewise, [Benchmarks](benchmarks.md) show both where Rust wins decisively (chunkwise causal
    linear, small-`n` GPU dispatch, single-binary serving) and where PyTorch's MKL / cuBLAS eager
    `f32` kernels remain faster.

## Drop-in example: Llama-3 GQA + RoPE scaling + KV cache

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::BF16, &dev);

let attn = Attention::new(
    AttentionConfig::huggingface(512, 8, 64)
        .kv_heads(2)
        .rotary_theta(500_000.0)
        .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
    vb.pp("self_attn"),
)?;

let mut cache = attn.new_cache(2048)?;
let prompt = Tensor::randn(0f32, 1., (1, 128, 512), &dev)?.to_dtype(DType::BF16)?;
let prefill = attn.forward_cached(&prompt, None, &mut cache)?; // (1, 128, 512)
let next_tok = Tensor::randn(0f32, 1., (1, 1, 512), &dev)?.to_dtype(DType::BF16)?;
let decoded = attn.forward_cached(&next_tok, None, &mut cache)?; // in-place KV cache update
```

## Pick your attention in 10 seconds

| Goal | Recommended module | Guide |
|---|---|---|
| **Llama / Mistral / Qwen / Gemma serving** | `mha::Attention` (`AttentionConfig::huggingface`) + `KvCache` / `PagedKvPool` | [Production serving & kernels](serving.md) |
| **Tiny KV cache for long contexts** | `mha::Attention` (MLA) + `MlaCache` (zero-decompression absorption) or `QuantizedKvCache` | [Multi-head attention](modules/mha.md) |
| **Custom sparsity without custom CUDA** | `flex::flex_attention` (`BlockMask` + `ScoreMod`) | [Frontier & programmable](modules/frontier.md) |
| **Noise-cancelling retrieval** | `diff_attn::DifferentialAttention` | [Frontier & programmable](modules/frontier.md) |
| **Constant-memory linear / hybrid LLM** | `gated_delta::GatedDeltaNet`, `linear::LinearAttention`, `infini::InfiniAttention` | [Efficient](modules/efficient.md) · [Frontier](modules/frontier.md) |
| **Multimodal diffusion (SD3 / Flux)** | `mmdit::MmDitAttention` + `RotaryEmbedding2D` | [Frontier & programmable](modules/frontier.md) |
| **Native sparse / content-routed long context** | `nsa::SparseAttention`, `reformer::LshSelfAttention`, `sinkhorn::SinkhornSelfAttention` | [Content-based sparse](modules/sparse.md) |
| **Protein / 3D geometric attention** | `alphafold::EvoformerBlock`, `ipa::IpaTransformer` | [AlphaFold2](modules/alphafold.md) |
| **Train in PyTorch, serve in Rust** | `attention_rs_bridge` + zero-copy `MmapBundle` | [From PyTorch to Rust](bridge.md) |

## What you get out of the box

- **One interface.** Sequence modules implement [`SelfAttention`](concepts.md#the-selfattention-trait):
  `forward(x, mask)` with `x` of shape `(batch, seq, dim)` and an optional `(batch, seq)` keep-mask.
- **PyTorch-compatible weights.** `to_q`, `to_kv`, `to_out`, … match the lucidrains `state_dict`
  naming so [converted checkpoints](checkpoints.md) load directly through `VarBuilder` or
  zero-copy `MmapBundle`.
- **Verified forward *and* backward passes.** 124 PyTorch parity fixtures, causality and
  mask-invariance property tests, SE(3) equivariance checks, and central finite-difference
  `backward()` gradient verification across 8 core modules ([Testing](testing.md)).

## Where to go next

| If you want to… | Read |
|---|---|
| drag-and-drop a Text/Image/Audio/Video/Multimodal Transformer & export a 1-click Google Colab `.ipynb` | [AutoTransformer Studio](studio.md) |
| play with all 42 mechanisms live in your browser | [Attention explorer](visualizer.md) |
| see which attention Amazon Ergo 1.1T, Llama 3/4, DeepSeek-V3, Qwen3-Next, Gemma 3, gpt-oss, FLUX & AlphaFold2 use + live KV calculator | [Real-world model atlas](models.md) |
| go from zero to your first cached forward pass in 5 minutes | [Getting started](getting-started.md) |
| deploy with KV caches, PagedAttention, FlashAttn-2, Metal SDPA, or FlexAttention | [Production serving & kernels](serving.md) |
| explore Differential Attention, Gated DeltaNet, MMDiT, and FlexAttention | [Frontier & programmable](modules/frontier.md) |
| understand shapes, masks, causality and naming | [Concepts](concepts.md) |
| compare all classic & specialized module families | [Modules](modules/mha.md) |
| train in PyTorch and serve as a single Rust binary | [From PyTorch to Rust](bridge.md) |
| load an existing PyTorch checkpoint | [Checkpoints](checkpoints.md) |
| inspect real Rust vs. PyTorch timings | [Benchmarks](benchmarks.md) |
| check every deliberate difference from PyTorch | [Differences from PyTorch](deviations.md) |
| port a new attention mechanism | [Contributing](contributing.md) |
| browse every Rust type and signature | [API reference](api.md) |

## Implemented

--8<-- "README.md:implemented"
