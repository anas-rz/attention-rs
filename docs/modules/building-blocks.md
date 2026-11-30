# Building blocks

The modules are built from public pieces: functions over per-head tensors, positional schemes and
small utilities. You can use these pieces to build your own layers. Per-head tensors are
`(batch, heads, seq, dim_head)`.

!!! note "Setup used by the examples on this page"

    ```rust
    use attention_rs::{positional, utils};
    use candle_core::{Device, Tensor};

    let dev = Device::Cpu;
    let q = Tensor::randn(0f32, 1., (2, 4, 16, 8), &dev)?;
    let k = Tensor::randn(0f32, 1., (2, 4, 16, 8), &dev)?;
    let v = Tensor::randn(0f32, 1., (2, 4, 16, 8), &dev)?;
    ```

## Attention functions

| Function | Computes |
|---|---|
| `utils::scaled_dot_product_attention(q, k, v, mask, causal, bias, scale)` | reference softmax attention |
| `mha::attend(q, k, v, mask, bias, &AttendOptions)` | x-transformers' `Attend`, with GQA, talking heads, sparse top-k, soft-clamp and sinks |
| `memory_efficient::memory_efficient_attention(...)` | exact attention in buckets, with an online softmax |
| `linear::linear_attention`, `linear::causal_linear_attention` | efficient attention (Shen) and its causal prefix-sum form |
| `performer::FastAttention` | FAVOR+ over per-head q, k, v, with its random projection |
| `local::local_attention(q, k, v, mask, &cfg, rotary)` | windowed attention |
| `nystrom::moore_penrose_iter_pinv(x, iters)` | iterative pseudo-inverse |
| `taylor::second_taylor_expansion(x, remove_even_power_dups)` | the Taylor feature map |

```rust
// standard causal attention with a key mask
let mask = Tensor::ones((2, 16), candle_core::DType::U8, &dev)?;
let out = utils::scaled_dot_product_attention(&q, &k, &v, Some(&mask), true, None, None)?;

// the same, through FAVOR+ random features
let fast = attention_rs::performer::FastAttention::new(8, None, true, 0, &dev)?;
let approx = fast.forward(&q, &k, &v)?;
```

## Positional schemes

| Item | Use |
|---|---|
| `positional::RotaryEmbedding` | RoPE over the first `rot_dim` features, `HalfSplit` or `Interleaved` layout |
| `positional::alibi_slopes(heads)`, `alibi_bias(heads, i, j, device)` | ALiBi slopes and the `(heads, i, j)` bias |
| `positional::RelativePositionBias` | T5 bucketed relative bias (`t5_relative_position_bucket`) |
| `positional::DynamicPositionBias` | MLP over relative distances |
| `positional::rotate_half`, `rotate_half_interleaved` | the rotary helpers |

```rust
use positional::{RotaryEmbedding, RotaryLayout};

let rope = RotaryEmbedding::with_layout(8, 10_000.0, RotaryLayout::Interleaved, &dev)?;
let q_rot = rope.rotate(&q, 0)?; // positions start at offset 0
let k_rot = rope.rotate(&k, 0)?;
let bias = positional::alibi_bias(4, 16, 16, &dev)?; // (4, 16, 16), add to the logits
```

!!! tip "Which rotary layout?"

    x-transformers and rotary-embedding-torch pair features as `(2i, 2i+1)` (`Interleaved`).
    GPT-NeoX, local-attention and linear-attention-transformer pair `i` with `i + d/2`
    (`HalfSplit`). Converted checkpoints only work with the layout they were trained with.

## Utilities

| Item | Use |
|---|---|
| `utils::MASK_VALUE` | `-1e30`, the logit for masked entries |
| `utils::split_heads(x, heads)`, `merge_heads(x)` | `(b, n, h·d) ↔ (b, h, n, d)` |
| `utils::repeat_kv(x, n_rep)` | repeat kv heads for GQA |
| `utils::causal_mask(i, j, device)` | "is masked" condition for causal attention, right-aligned |
| `utils::key_mask_to_cond(mask)` | `(b, j)` keep-mask to a `(b, 1, 1, j)` "is masked" condition |
| `utils::masked_fill(x, cond, value)` | fill where `cond` is set |
| `utils::pad_to_multiple(x, dim, multiple)` | right-pad with zeros; returns the padding added |
| `utils::cumsum(x, dim)` | prefix sum |
| `utils::Rng` | small seeded RNG (normal, uniform) for reproducible random features |
