# Content-based sparse attention

In these modules, each query attends to a subset of the keys, and the subset is chosen from the
content of the tokens. Sinkhorn sorts buckets, Routing clusters tokens with k-means, Reformer
hashes them, and Native Sparse Attention ranks blocks.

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

!!! warning "Routing sees masked and future tokens"

    In Sinkhorn, Routing and Reformer, the routing step (sort net, k-means assignment or hashing)
    sees every token, including masked ones. So a masked token can change which buckets kept
    tokens attend to. For Routing and Reformer, future tokens can do the same, so their causal
    modes are not strictly causal. The PyTorch modules behave the same way. See
    [Content-based routing](../deviations.md#content-based-routing).

## Sinkhorn attention

Tay 2020, `sinkhorn-transformer`. The sequence is split into buckets. A small sort net scores,
for each query bucket, which key buckets it should attend to. Each query bucket then attends to
its own bucket plus the `n_top_buckets` chosen ones.

```rust
// dim, heads, dim_head, bucket_size, max_seq_len
let mut cfg = SinkhornConfig::new(64, 4, 16, 4, 16);
cfg.causal = true;
let attn = SinkhornSelfAttention::new(cfg, vb.pp("sinkhorn"))?;
let y = attn.forward(&x, None)?; // n must be a multiple of bucket_size
```

| Field | Default | Meaning |
|---|---|---|
| `n_top_buckets` | 1 | key buckets chosen per query bucket |
| `temperature` | 0.75 | softmax temperature of the differentiable top-k |
| `use_simple_sort_net` | `false` | a learned projection instead of the attention sort net; inputs must then be exactly `max_seq_len` long |
| `n_sortcut` | 0 | non-causal: all query buckets use the same top `n_sortcut` buckets |
| `kv_bucket_size` | `None` | non-causal: a different key/value bucket size |
| `n_local_attn_heads` | 0 | the first heads use plain local attention |

Only the deterministic mode, with the differentiable top-k, is ported. The Gumbel-Sinkhorn mode
samples noise even at inference, so it can't be tested against PyTorch.

## Routing attention

Roy 2020, `routing-transformer`. Queries and keys are assigned to learned k-means centroids. Each
centroid takes its `window_size` closest queries and keys, and attention runs inside each cluster.
Each query's output is averaged over the clusters that picked it; queries that no cluster picked
output zero.

```rust
// dim, heads, dim_head, max_seq_len, window_size  (clusters = max_seq_len / window_size)
let mut cfg = RoutingConfig::new(64, 4, 16, 16, 4);
cfg.causal = true;
cfg.local_attn_heads = 2; // half the heads use local windowed attention
let attn = RoutingAttention::new(cfg, vb.pp("routing"))?;
let y = attn.forward(&x, None)?;
```

Further options are `shared_qk`, `num_mem_kv`, `rotary`, `local_attn_window_size`,
`local_attn_radius_blocks` and `local_rel_pos_emb`. The centroids are loaded as fixed weights
(`global_attn.kmeans.means`), as at inference. The EMA update and the commitment loss used in
training aren't implemented.

## Reformer (LSH attention)

Kitaev 2020, `reformer-pytorch`. Queries and keys are shared. In each of `n_hashes` rounds, the
vectors are hashed with a random rotation and the sequence is sorted by bucket. Attention then
runs within chunks of `bucket_size` plus the previous chunk. The rounds are combined, weighted by
their softmax normalisers. Short inputs (up to `full_attn_thres`, by default `bucket_size`) use
exact shared-QK attention instead.

```rust
let mut cfg = LshConfig::new(64, 4, 16);
cfg.bucket_size = 4; // n + num_mem_kv must be a multiple of 2 · bucket_size
cfg.n_hashes = 2;
cfg.causal = true;
let attn = LshSelfAttention::new(cfg, vb.pp("lsh"))?;
let y = attn.forward(&x, None)?;
```

The hash rotations come from a seeded generator (`hash_seed`), so outputs are deterministic. To
supply your own, pass a tensor of shape `attn.rotations_shape(b, n)` to `forward_with_rotations`.
PyTorch draws new rotations on every call.

## Native Sparse Attention

Yuan 2025 (DeepSeek), `native-sparse-attention-pytorch`. Three branches are mixed per head and
token by a learned sigmoid gate:

1. **Compressed.** Overlapping blocks of keys and values are each compressed to one token by an
   MLP.
2. **Selected.** The compressed attention scores rank blocks, and each query attends at full
   resolution to its top `num_selected_blocks` blocks.
3. **Sliding window.** Exact local attention.

```rust
// dim, dim_head, heads, sliding_window_size, compress_block_size,
// compress_block_sliding_stride, selection_block_size, num_selected_blocks
let mut cfg = NsaConfig::new(64, 16, 4, 4, 4, 2, 4, 2);
cfg.causal = true;
cfg.kv_heads = Some(2); // grouped-query
let attn = SparseAttention::new(cfg, vb.pp("nsa"))?;
let y = attn.forward(&x, None)?;
```

Constraints:

- `heads` divisible by `kv_heads`;
- `compress_block_size ≥ compress_block_sliding_stride > 0`;
- `selection_block_size` divisible by the stride.

The module doesn't accept masks.

!!! warning "Head grouping and gate initialisation"

    Query heads are grouped per kv head as `(kv_head, group)`, which is the reverse of
    x-transformers' order. On a fresh `VarMap`, the gate's biases start at zero; PyTorch starts
    them at `[-2, -2, 2]`, favouring the sliding window.
