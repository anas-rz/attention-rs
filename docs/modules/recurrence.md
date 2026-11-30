# Memory and recurrence

These modules process long or streaming inputs in pieces and carry information between the
pieces. Each one can be called on a whole sequence through `SelfAttention::forward`, and also
piece by piece with the state passed along explicitly. Property tests check that two calls with
the state passed along give the same result as one call over the whole input.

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

## Infini-attention

Munkhdalai 2024, `infini-transformer-pytorch`. Each segment does causal softmax attention within
itself and also reads a compressive memory of all earlier segments. The memory is a
linear-attention key/value matrix. A learned per-head gate mixes the two. After each segment,
its keys and values are added to the memory. Optionally the delta rule applies: only the part
the memory can't already predict is stored, with a learned write strength per token.

```rust
// dim, heads, dim_head, use_mem_delta_rule, learned_delta_update
let attn = InfiniAttention::new(64, 4, 16, true, false, vb.pp("infini"))?;

// the whole input in segments of 8, starting from an empty memory
let (y, memories) = attn.forward_segments(&x, 8, None)?;

// or one segment at a time, carrying the memory
let (y1, mem) = attn.forward_segment(&x.narrow(1, 0, 8)?, None)?;
let (y2, mem) = attn.forward_segment(&x.narrow(1, 8, 8)?, Some(&mem))?;
```

`Memories { kv, norm }` holds the memory matrix `(b, h, dim_head, dim_head)` and its normaliser
`(b, h, dim_head)`. `SelfAttention::forward` treats the input as a single segment with no past
memory. Masks aren't supported.

## Block-Recurrent attention

Hutchins 2022, `block-recurrent-transformer-pytorch`. The sequence is processed in blocks of
`block_width`. Each block attends causally to itself and to the previous block's keys and values
(Transformer-XL memory), with one shared key/value head and xPos rotary.

With `num_state_vectors > 0`, the layer is recurrent. Every block reads the state vectors through
cross-attention, then writes new ones through a learned gate.

```rust
// dim, heads, dim_head, block_width, num_state_vectors (0 = plain XL-memory layer)
let cfg = BlockRecurrentConfig::new(64, 4, 16, 8, 4);
let attn = BlockRecurrentAttention::new(cfg, vb.pp("block_recurrent"))?;

// whole sequence, from empty memory and the learned initial states
let (y, xl_memories, states) = attn.forward_blocks(&x, None, None)?;

// continue with the next chunk of the stream
let next = Tensor::randn(0f32, 1., (2, 8, 64), &dev)?;
let (y2, xl_memories, states) = attn.forward_blocks(&next, xl_memories.as_ref(), states.as_ref())?;
```

`forward_block` runs one block (`n ≤ block_width`) and returns `(out, memories, states)`.
`initial_states(b)` returns the learned initial states broadcast to the batch. QK RMSNorm
(`qk_rmsnorm`) defaults to on for recurrent layers, as in `BlockRecurrentTransformer`. Masks
aren't supported.

## Perceiver AR

Hawthorne 2022, `perceiver-ar-pytorch` (`CausalPrefixAttention`). The last `n` positions of a long
sequence are the queries. They attend causally to a long prefix plus themselves, so the cost is
`O(n · (prefix + n))`, and later layers only process the `n` positions.

```rust
// dim, heads, dim_head, rotary_dim (PerceiverAR uses max(32, dim_head / 2))
let attn = CausalPrefixAttention::new(64, 4, 16, Some(8), vb.pp("prefix_attn"))?;
let prefix = Tensor::randn(0f32, 1., (2, 48, 64), &dev)?;
let prefix_mask = Tensor::ones((2, 48), DType::U8, &dev)?;
let y = attn.forward(&x, &prefix, Some(&prefix_mask))?; // (2, 16, 64)
```

Keys sit at positions `0..prefix + n` and queries at `prefix..prefix + n` for the rotary
embedding. The mask covers the prefix only; the queries always see themselves causally.
