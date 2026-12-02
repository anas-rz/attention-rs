# attention-rs

Attention mechanisms in Rust on [candle](https://github.com/huggingface/candle), ported from
[Phil Wang (lucidrains)](https://github.com/lucidrains)'s PyTorch implementations.

Each module is checked against the PyTorch package it was ported from. The Rust module loads the
PyTorch weights, runs the same inputs, and must match to within `1e-5 + 1e-4 · max|torch|`; in
practice the differences are around `1e-7` relative to the output scale (see the
[parity log](parity-log.md)).

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);

let attn = Attention::new(
    AttentionConfig::new(512, 8, 64).causal(true).rotary(true).kv_heads(2), // GQA + RoPE
    vb.pp("attn"),
)?;
let x = Tensor::randn(0f32, 1., (2, 128, 512), &dev)?;
let y = attn.forward(&x, None)?; // (2, 128, 512)
```

## What you get

- **One interface.** Sequence modules implement [`SelfAttention`](concepts.md#the-selfattention-trait):
  `forward(x, mask)` with `x` of shape `(batch, seq, dim)` and an optional `(batch, seq)` keep-mask.
- **Same parameter names as PyTorch.** `to_q`, `to_kv`, `to_out`, … follow the lucidrains
  `state_dict`, so [converted checkpoints](checkpoints.md) load through `VarBuilder`.
- **The same numbers.** Ports match the reference implementations down to their quirks. Where the
  reference has a bug, the port either reproduces it (to keep trained weights working) or fixes
  it and says so; see [Differences from PyTorch](deviations.md).
- **Tests.** Each module has parity cases against PyTorch plus property tests: causality, mask
  invariance, agreement with exact attention, and symmetry for IPA. See [Testing](testing.md).

## Where to go next

| If you want to… | Read |
|---|---|
| add the crate and run a first module | [Getting started](getting-started.md) |
| understand shapes, masks, causality and naming | [Concepts](concepts.md) |
| see how each attention type works, interactively | the [Attention explorer](visualizer.md) |
| pick a mechanism | the [Modules](modules/mha.md) pages |
| train in PyTorch and serve from Rust | [From PyTorch to Rust](bridge.md) |
| load a PyTorch checkpoint | [Checkpoints](checkpoints.md) |
| compare speed with PyTorch | [Benchmarks](benchmarks.md) |
| see where behaviour differs from PyTorch | [Differences from PyTorch](deviations.md) |
| port a new mechanism | [Contributing](contributing.md) |
| browse every type and function | the [API reference](api.md) |

## Implemented

--8<-- "README.md:implemented"
