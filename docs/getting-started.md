# Getting started

## Add the crate

attention-rs isn't on crates.io yet; depend on it from Git, next to candle:

```toml
[dependencies]
attention-rs = { git = "https://github.com/anas-rz/attention-rs" }
candle-core = "0.11.1"
candle-nn = "0.11.1"
```

The crate uses the Rust 2024 edition, so it needs Rust 1.85 or newer. Besides candle, it depends
only on `serde_json` and `safetensors`, for the default `bundle` feature, which loads layers trained
in PyTorch ([From PyTorch to Rust](bridge.md)). To build without them, use
`default-features = false`.

## A first module

Every module is built from a `VarBuilder`. A builder backed by a fresh `VarMap` creates new
(randomly initialised) parameters; one backed by a safetensors file
[loads trained weights](checkpoints.md).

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

`vb.pp("attn")` puts the module's parameters under the `attn.` prefix (`attn.to_q.weight`, …), the
same way a PyTorch parent module would name a child called `attn`.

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
module that doesn't accept masks returns an error when given one, rather than silently ignoring
it. See [Concepts](concepts.md#masks) for what masking does.

## Choosing a module

Every module page starts with a summary of when to use each mechanism, and the
[Attention explorer](visualizer.md) shows each one interactively. In short:

- **Exact attention:** [`Attention`](modules/mha.md) (MHA/MQA/GQA/MLA with the x-transformers
  options), or [`MemoryEfficientAttention`](modules/efficient.md#memory-efficient-attention) when
  memory is the constraint. Both give the same result.
- **Long sequences, approximate:** linear, Performer, Linformer, Nyström, local windows,
  Long-Short, H-Transformer, FLASH and Taylor-series attention on
  [Efficient attention](modules/efficient.md); content-routed sparse attention (Sinkhorn,
  Routing, Reformer, Native Sparse Attention) on [Content-based sparse attention](modules/sparse.md).
- **Streams and very long contexts:** Infini-attention, Block-Recurrent and Perceiver AR on
  [Memory and recurrence](modules/recurrence.md).
- **Sets, latents and two-way cross-attention:** Perceiver, ISAB and bidirectional
  cross-attention on [Latent and cross-attention](modules/latent.md).
- **Images and video:** axial, Segformer and TimeSformer attention on
  [Vision and video](modules/vision.md).
- **Proteins:** the Evoformer and Invariant Point Attention on [AlphaFold2](modules/alphafold.md).

## Devices and dtypes

Modules run on any candle device. Pass `Device::new_cuda(0)?` or `Device::new_metal(0)?` (with the
matching candle feature enabled) when creating the `VarBuilder` and the inputs. The parity tests
run in `f32` on the CPU; other dtypes work where candle supports the operations, but aren't
checked against PyTorch.
