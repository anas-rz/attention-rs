# Getting started

**From zero to a verified, cached, mixed-precision attention layer in 5 minutes — zero Python required.**

## Step 1 (10 seconds · zero install): Design or compare visually

Skip reading five papers before writing code. Pick your attention architecture visually in the
**[AutoTransformer Studio](studio.md)**, compare 28 real frontier models' KV caches in the
**[Real-world model atlas](models.md)**, or test all **42 mechanisms** live in the
**[Attention explorer](visualizer.md)** — all 100% offline in your browser.

## Step 2 (60 seconds): Add the crate & run your first module

`attention-rs` uses Rust 2024 (Rust 1.85+). Add it from Git alongside `candle`:

```toml
[dependencies]
attention-rs = { git = "https://github.com/anas-rz/attention-rs" }
candle-core = "0.11.1"
candle-nn = "0.11.1"
```

!!! tip "Minimal dependency footprint"

    With `default-features = false`, `attention-rs` depends **only** on `candle-core` and
    `candle-nn`. The default `bundle` feature adds `serde_json` and `safetensors` for loading
    PyTorch-trained bundles ([From PyTorch to Rust](bridge.md)).

Every module is built from a `VarBuilder`. A builder backed by a fresh `VarMap` creates new
randomly initialized weights; one backed by a safetensors file [loads trained weights](checkpoints.md):

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

    // 4 heads of 16 dims over a 64-dim model, causal, with rotary embeddings.
    let attn = Attention::new(
        AttentionConfig::new(64, 4, 16).causal(true).rotary(true),
        vb.pp("attn"),
    )?;

    let x = Tensor::randn(0f32, 1., (2, 10, 64), &dev)?;
    let y = attn.forward(&x, None)?;
    assert_eq!(y.dims(), &[2, 10, 64]);
    Ok(())
}
```

`vb.pp("attn")` places parameters under the `attn.` prefix (`attn.to_q.weight`, …) — identical to
a PyTorch parent module with a child named `attn`. Invalid shapes or configs always return
`candle_core::Result::Err` rather than panicking.

## Step 3 (5 minutes): Switch to production serving

Ready for Llama/Qwen/Mistral weights, `BF16`/`F16`, and fast autoregressive decoding? Swap
`AttentionConfig::new` for `AttentionConfig::huggingface` and attach a pre-allocated `KvCache`:

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu; // or Device::new_cuda(0)? / Device::new_metal(0)?
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::BF16, &dev);

    // Contiguous GQA + half-split RoPE + Llama-3 long-context scaling
    let attn = Attention::new(
        AttentionConfig::huggingface(512, 8, 64)
            .kv_heads(2)
            .rotary_theta(500_000.0)
            .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
        vb.pp("self_attn"),
    )?;

    let mut cache = attn.new_cache(2048)?;
    let prompt = Tensor::randn(0f32, 1., (1, 32, 512), &dev)?.to_dtype(DType::BF16)?;
    let _prefill = attn.forward_cached(&prompt, None, &mut cache)?;

    let next_tok = Tensor::randn(0f32, 1., (1, 1, 512), &dev)?.to_dtype(DType::BF16)?;
    let _decoded = attn.forward_cached(&next_tok, None, &mut cache)?;
    Ok(())
}
```

For PagedAttention with COW prefix sharing, zero-decompression MLA caches, INT8 KV caches, ragged
`varlen` packing, and programmable `FlexAttention`, see
[Production serving & kernels](serving.md).

## Masks

A mask is a `(batch, seq)` `u8` tensor with `1` for tokens to keep and `0` for padding:

```rust
// batch item 0 keeps all 10 tokens, batch item 1 keeps the first 6
let mask = Tensor::from_vec(
    [vec![1u8; 10], vec![1, 1, 1, 1, 1, 1, 0, 0, 0, 0]].concat(),
    (2, 10),
    &dev,
)?;
let y = attn.forward(&x, Some(&mask))?;
```

Not every module accepts masks; the [Implemented](index.md#implemented) table lists which do. A
module that doesn't accept masks returns an error when given one rather than silently ignoring it.
See [Concepts](concepts.md#masks) for exact masking semantics.

## Choosing a module

Every module page starts with when to use each mechanism, and the
[Attention explorer](visualizer.md) lets you compare them side-by-side. In short:

- **Exact & serving attention:** [`Attention`](modules/mha.md) (MHA/MQA/GQA/MLA + x-transformers
  options + 5 KV cache types) or [`MemoryEfficientAttention`](modules/efficient.md#memory-efficient-attention)
  when peak attention memory is the constraint.
- **Frontier & programmable:** [`DifferentialAttention`](modules/frontier.md#differential-attention),
  [`GatedDeltaNet`](modules/frontier.md#gated-deltanet-gated-linear-attention-gla), [`MmDitAttention`](modules/frontier.md#mmdit-joint-multimodal-attention),
  and [`flex_attention`](modules/frontier.md#flexattention-blockmask-scoremod) on
  [Frontier & programmable](modules/frontier.md).
- **Long sequences, approximate:** linear (chunkwise parallel causal scan), Performer, Linformer,
  Nyström, local windows, Long-Short, H-Transformer, FLASH, and Taylor-series attention on
  [Efficient attention](modules/efficient.md); content-routed sparse attention (Sinkhorn, Routing,
  Reformer, Native Sparse Attention) on [Content-based sparse attention](modules/sparse.md).
- **Streams & very long contexts:** Infini-attention, Block-Recurrent, and Perceiver AR on
  [Memory and recurrence](modules/recurrence.md).
- **Sets, latents & two-way cross-attention:** Perceiver, ISAB, and bidirectional cross-attention on
  [Latent and cross-attention](modules/latent.md).
- **Images & video:** axial, Segformer, and TimeSformer attention on
  [Vision and video](modules/vision.md).
- **Proteins & 3D geometry:** the Evoformer and Invariant Point Attention on
  [AlphaFold2](modules/alphafold.md).

## Devices, hardware features & mixed precision

Modules run on any candle device (`Device::Cpu`, `Device::new_cuda(0)?`, `Device::new_metal(0)?`).
Enable hardware kernels directly via Cargo features:

```toml
[dependencies]
# Apple Silicon (fused Metal SDPA + Accelerate BLAS):
attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["metal", "accelerate"] }
# NVIDIA GPUs (CUDA FlashAttention-2):
# attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["flash-attn"] }
# Intel CPUs (MKL BLAS):
# attention-rs = { git = "https://github.com/anas-rz/attention-rs", features = ["mkl"] }
```

All core modules support `DType::F32`, `DType::F16`, and `DType::BF16` with `F32`-accumulated
softmax/norms, `F16`-safe mask values, and automatic differentiable fallback during training
(`track_op()`). See [Production serving & kernels](serving.md) for backend dispatch details and
zero-copy `MmapBundle` loading.
