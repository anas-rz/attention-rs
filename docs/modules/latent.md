# Latent and cross-attention

These modules attend between two sets of tokens: a small latent array and a long input, or two
sequences that update each other. When `m` latents stand in for the `n` inputs, the cost drops
from `O(n²)` to `O(n · m)`.

!!! note "Setup used by the examples on this page"

    ```rust
    use attention_rs::prelude::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let x = Tensor::randn(0f32, 1., (2, 16, 64), &dev)?;
    ```

## Perceiver attention

Jaegle 2021, `perceiver-pytorch`. This is the `PreNorm(Attention)` used in a `PerceiverBlock`. A
latent array cross-attends to the input, and the latents then self-attend with a second module.

```rust
// dim, context_dim (Some = cross-attention), heads, dim_head, queries_contribute_kv, prenorm
let cross = PerceiverAttention::new(64, Some(32), 1, 16, false, true, vb.pp("cross"))?;
let latent_self = PerceiverAttention::new(64, None, 4, 16, false, true, vb.pp("self"))?;

let latents = Tensor::randn(0f32, 1., (2, 8, 64), &dev)?;
let input = Tensor::randn(0f32, 1., (2, 100, 32), &dev)?;
let input_mask = Tensor::ones((2, 100), DType::U8, &dev)?;

// latents attend to the input
let latents = cross.forward_with_context(&latents, Some(&input), Some(&input_mask), false)?;
// latents attend to themselves
let latents = latent_self.forward(&latents, None)?;
```

Options:

- **`queries_contribute_kv`.** The latents join the key/value set, Perceiver IO style. This needs
  `context_dim == dim`.
- **Inverted attention.** Set per call with the last argument of `forward_with_context`. The
  softmax runs over the queries and is then L1-renormalised over the keys, as in slot attention.
- **`prenorm`.** With it, the parameters load as `PreNorm` stores them (`norm`, `norm_context`,
  `fn.*`). Without it, they load as the bare `Attention`.

The mask covers the keys. Outputs at masked positions aren't zeroed, as in PyTorch.

## Induced Set Attention Block

Lee 2019 (Set Transformer), `isab-pytorch`. A small set of latents attends to the input set, then
the input attends back to the updated latents. The latents can be learned (`num_latents`) or
passed per call, and can also attend to themselves. The first step can use inverted attention.

```rust
// dim, heads, num_latents (None = pass latents to forward), latent_self_attend, inverted_attention
let isab = Isab::new(64, 4, Some(6), false, false, vb.pp("isab"))?;
let (out, latents) = isab.forward(&x, None, None)?; // (2, 16, 64), (2, 6, 64)

let external = Isab::new(64, 4, None, false, true, vb.pp("isab_ext"))?;
let my_latents = Tensor::randn(0f32, 1., (5, 64), &dev)?; // (m, dim) or (b, m, dim)
let (out, latents) = external.forward(&x, Some(&my_latents), None)?;
```

As in `ISAB`, the inner attentions use `dim_head = 64`.

## Bidirectional cross-attention

`bidirectional-cross-attention`. A sequence and a context share one similarity matrix. Its softmax
over the keys updates the sequence from the context, and its softmax over the queries updates the
context from the sequence, both in a single step.

```rust
// dim, heads, dim_head, context_dim (None = dim), talking_heads, prenorm
let attn = BidirectionalCrossAttention::new(64, 4, 16, Some(32), false, true, vb.pp("bidir"))?;
let context = Tensor::randn(0f32, 1., (2, 20, 32), &dev)?;
let (x_out, context_out) = attn.forward(&x, &context, None, None)?; // (2, 16, 64), (2, 20, 32)
```

The two masks are `(b, i)` over `x` and `(b, j)` over the context.
