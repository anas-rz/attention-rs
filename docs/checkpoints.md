# Loading PyTorch checkpoints

!!! tip "Training a new model?"

    If you're training the model yourself, [From PyTorch to Rust](bridge.md) is simpler. Its bundles
    carry the config with the weights, and `build_self_attention` rebuilds each layer from them. This
    page is for existing lucidrains checkpoints.

Parameter names and shapes match the `state_dict` of the lucidrains module each port follows. To
load a trained PyTorch module, save its `state_dict` and build the Rust module with the same
configuration from a `VarBuilder` over that file.

## 1. Export the `state_dict`

safetensors is the simplest format to load from Rust:

```python
import torch
from safetensors.torch import save_file
from x_transformers.x_transformers import Attention

attn = Attention(dim=512, heads=8, dim_head=64, causal=True)
# ... train or load weights ...

state = {}
for name, t in attn.state_dict().items():
    t = t.detach().contiguous().clone()  # clone: safetensors rejects shared storage
    if t.dtype == torch.bool:
        t = t.to(torch.uint8)            # candle has no bool dtype
    state[name] = t
save_file(state, "attn.safetensors")
```

`VarBuilder::from_pth` can also read a `.pth` file directly.

## 2. Build the module from the file

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

let dev = Device::Cpu;
// SAFETY: the file must not change while it is memory-mapped.
let vb = unsafe { VarBuilder::from_mmaped_safetensors(&["attn.safetensors"], DType::F32, &dev)? };
let attn = Attention::new(AttentionConfig::new(512, 8, 64).causal(true), vb)?;
```

The configuration has to match the PyTorch one. A parameter that's missing or has the wrong shape
is an error at construction time, not a silent re-initialisation.

## Modules inside a larger model

When the attention layer is part of a bigger model, its keys carry the parent's prefix, for
example `layers.0.0.to_q.weight`. Print the keys to find the prefix:

```python
print([k for k in model.state_dict() if k.endswith("to_q.weight")])
```

Then select that prefix with `pp`:

```rust
let attn = Attention::new(AttentionConfig::new(512, 8, 64), vb.pp("layers").pp("0").pp("0"))?;
```

## Stored buffers

Some modules keep non-trainable state that the port loads as a parameter:

| Module | Key | What it is |
|---|---|---|
| `PerformerAttention` | `fast_attention.projection_matrix` | the random features |
| `RoutingAttention` | `global_attn.kmeans.means` | the k-means centroids |
| `NystromAttention` | `res_conv.weight` | Conv2d-shaped `(heads, 1, k, 1)` residual kernel |
| `PerceiverAttention` (prenorm) | `norm.*`, `norm_context.*`, `fn.*` | the `PreNorm` wrapper |

Buffers that PyTorch registers as non-persistent aren't in the `state_dict`; the port recomputes
them (rotary frequencies, ALiBi slopes).

!!! note "x-transformers positions live outside `Attention`"

    In x-transformers, rotary embeddings and ALiBi belong to `AttentionLayers` and are passed into
    `Attention` at call time. Here they are options of the module itself (`.rotary(true)`,
    `.alibi(true)`). They have no learned weights, so the same checkpoint loads either way; just
    set the option to match the model.

    The learned T5 and dynamic position biases are different. This port loads them from
    `<attention prefix>.rel_pos.*`, but an x-transformers model stores them once, on
    `AttentionLayers` (`attn_layers.rel_pos.*`). Copy those tensors under each attention layer's
    prefix when you export.

## A worked example

`parity/generate.py` does this for every module. It builds the PyTorch module, writes its
`state_dict` and inputs to safetensors, and `tests/parity.rs` reads the file and builds the Rust
module with `VarBuilder::from_tensors`. To see the exact configuration and prefix that a module
needs, look up its builder in the generator and its arm of `run()` in the test.
