# Multi-head attention

`mha::Attention` is exact softmax attention with the options of x-transformers' `Attention`. It
covers multi-head, multi-query and grouped-query attention, rotary and ALiBi positions, T5 and
dynamic position biases, cross-attention and multi-latent attention. Every option is off by
default.

!!! note "Setup used by the examples on this page"

    ```rust
    use attention_rs::prelude::*;
    use attention_rs::mha::RelPosBias;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let x = Tensor::randn(0f32, 1., (2, 16, 64), &dev)?;
    ```

## Basic use

`AttentionConfig::new(dim, heads, dim_head)` gives standard multi-head attention. Options are
builder methods:

```rust
let attn = Attention::new(AttentionConfig::new(64, 8, 16), vb.pp("mha"))?;
let y = attn.forward(&x, None)?; // (2, 16, 64)

let causal = Attention::new(
    AttentionConfig::new(64, 8, 16).causal(true).rotary(true),
    vb.pp("causal"),
)?;
let y = causal.forward(&x, None)?;
```

## Key/value heads: MHA, MQA, GQA

| `kv_heads` | Mechanism |
|---|---|
| `heads` (default) | multi-head attention |
| `1` | multi-query attention (Shazeer 2019) |
| `1 < kv_heads < heads` | grouped-query attention (Ainslie 2023) |

```rust
let gqa = Attention::new(AttentionConfig::new(64, 8, 16).kv_heads(2), vb.pp("gqa"))?;
```

!!! warning "Head order"

    Query head `i` uses kv head `i % kv_heads`, as in x-transformers' `(r kvh)` repetition. The
    HF/Llama convention is `i / n_rep`. Converting Llama-style weights therefore needs a
    permutation of the query heads.

## Positions

| Option | Builder | Notes |
|---|---|---|
| Rotary (RoPE) | `.rotary(true)` | interleaved pairs, rotating `dim_head / 2` features by default |
| Rotary width | `.rotary_dim(n)` | rotate `n` features per head instead |
| ALiBi | `.alibi(true)` | queries right-aligned against keys, as in x-transformers |
| T5 bias | `.rel_pos(RelPosBias::T5 { num_buckets, max_distance })` | loaded from `rel_pos.*` |
| Dynamic bias | `.rel_pos(RelPosBias::Dynamic { dim, depth, log_distance, norm })` | MLP over distances |

```rust
let t5 = Attention::new(
    AttentionConfig::new(64, 8, 16).rel_pos(RelPosBias::T5 { num_buckets: 32, max_distance: 128 }),
    vb.pp("t5"),
)?;
```

## Cross-attention

With `.dim_context(d)`, keys and values are projected from a context of width `d`. Call
`forward_with_context`:

```rust
let cross = Attention::new(AttentionConfig::new(64, 8, 16).dim_context(32), vb.pp("cross"))?;
let context = Tensor::randn(0f32, 1., (2, 40, 32), &dev)?;
let context_mask = Tensor::ones((2, 40), DType::U8, &dev)?;
let y = cross.forward_with_context(&x, Some(&context), Some(&context_mask))?; // (2, 16, 64)
```

In cross-attention, the mask covers the context (the keys). In self-attention, it also zeroes the
outputs at masked positions.

## x-transformers options

| Option | Builder | x-transformers kwarg |
|---|---|---|
| QK-norm / cosine-sim attention | `.qk_norm(true)`, `.qk_norm_groups(g)`, `.qk_norm_scale(s)`, `.qk_norm_dim_scale(true)` | `qk_norm`, `qk_norm_groups`, `qk_norm_scale`, `qk_norm_dim_scale` |
| Memory key/values | `.num_mem_kv(n)` | `num_mem_kv` |
| Zero key/value | `.add_zero_kv(true)` | `add_zero_kv` |
| Talking heads | `.pre_talking_heads(true)`, `.post_talking_heads(true)` | `pre_talking_heads`, `post_talking_heads` |
| Sparse top-k | `.sparse_topk(k)` | `sparse_topk` |
| Logit soft-clamping | `.logit_softclamp(v)` | `softclamp_logits`, `logit_softclamp_value` |
| Per-head output scale | `.head_scale(true)` | `head_scale` |
| Value gates | `.gate_values(true)` | `gate_values` |
| Output gate | `.output_gate(true)` | `output_gate` |
| Learned attention sinks | `.head_learned_sink(true)` | `head_learned_sink` |

```rust
let fancy = Attention::new(
    AttentionConfig::new(64, 8, 16)
        .causal(true)
        .kv_heads(2)
        .qk_norm(true)
        .num_mem_kv(4)
        .logit_softclamp(50.0)
        .head_learned_sink(true),
    vb.pp("fancy"),
)?;
let y = fancy.forward(&x, None)?;
```

## Multi-latent attention

DeepSeek-V2's multi-latent attention projects queries and keys/values from low-rank latents.
With decoupled RoPE, the last `latent_rope_subheads` key heads are projected directly from the
input, and only those heads (of queries and keys) are rotated.

`.latent_q(d)` and `.latent_kv(d)` correspond to x-transformers' `use_latent_q=True, dim_latent_q=d`
and `use_latent_kv=True, dim_latent_kv=d`, and `.latent_rope_subheads(n)` to `latent_rope_subheads`.

```rust
let mla = Attention::new(
    AttentionConfig::new(64, 8, 16)
        .latent_q(32)
        .latent_kv(16)
        .rotary(true)
        .latent_rope_subheads(2),
    vb.pp("mla"),
)?;
let y = mla.forward(&x, None)?;
```

## The `attend` function

The attention core is also available on its own as `mha::attend(q, k, v, mask, bias, &opts)`,
with an `AttendOptions` for the per-call settings. It follows the order of operations of
x-transformers' `Attend`. See the [API reference](../api.md).
