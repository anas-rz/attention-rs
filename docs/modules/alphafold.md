# AlphaFold2

Jumper 2021. These are ports of two lucidrains packages:

- `alphafold2-pytorch` gives the Evoformer, which updates an MSA representation `(b, rows, n, dim)`
  and a pair representation `(b, n, n, dim)`.
- `invariant-point-attention` gives the structure module, which updates per-residue rigid frames.

The modules work on 2-D representations and frames, so they have their own `forward` methods
instead of `SelfAttention`. Masks are `u8` keep-masks shaped like the representation without its
feature dim, and they hide masked queries and keys alike.

!!! note "Setup used by the examples on this page"

    ```rust
    use attention_rs::prelude::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    let (b, rows, n, dim) = (2, 3, 10, 32);
    let pair = Tensor::randn(0f32, 1., (b, n, n, dim), &dev)?;
    let msa = Tensor::randn(0f32, 1., (b, rows, n, dim), &dev)?;
    ```

## Axial and triangle attention

`AlphaFoldAxialAttention` (`alphafold::AxialAttention`) is gated multi-head attention along the
rows or the columns of a 2-D representation. It can be biased per head by a projection of an
edge tensor:

- **Triangle attention.** Row attention over the pair representation, with the pair
  representation as its own edges, is triangle attention around the starting node. Column
  attention is the version around the ending node.
- **MSA row attention.** Row attention over the MSA, with the pair representation as edges.
- **MSA column global attention.** With `global_query_attn`, the queries are averaged over the
  other axis.

```rust
// dim, heads, dim_head, row_attn, accept_edges, global_query_attn
let tri_start = AlphaFoldAxialAttention::new(dim, 4, 8, true, true, false, vb.pp("tri_start"))?;
let pair_mask = Tensor::ones((b, n, n), DType::U8, &dev)?;
let update = tri_start.forward(&pair, Some(&pair), Some(&pair_mask))?; // (b, n, n, dim)

let msa_row = AlphaFoldAxialAttention::new(dim, 4, 8, true, true, false, vb.pp("msa_row"))?;
let update = msa_row.forward(&msa, Some(&pair), None)?; // (b, rows, n, dim)
```

As in PyTorch, a LayerNorm is applied before attention, while the edges are used unnormalised.
The attention output is gated by a sigmoid.

## Triangle multiplicative update

`TriangleMultiplicativeModule` is the "outgoing" or "ingoing" triangle update over the pair
representation. Outgoing computes `out[i, j] = Σ_k left[i, k] · right[j, k]`, and ingoing
`out[i, j] = Σ_k left[k, j] · right[k, i]`.

```rust
// dim, hidden_dim (upstream default: dim), outgoing
let outgoing = TriangleMultiplicativeModule::new(dim, dim, true, vb.pp("tri_out"))?;
let update = outgoing.forward(&pair, None)?;
```

## Outer-product mean

`OuterMean` updates the pair representation from the MSA.

```rust
let outer = OuterMean::new(dim, dim, vb.pp("outer_mean"))?; // dim, hidden_dim
let msa_mask = Tensor::ones((b, rows, n), DType::U8, &dev)?;
let update = outer.forward(&msa, Some(&msa_mask))?; // (b, n, n, dim)
```

!!! info "Masked means are divided twice"

    With a mask, alphafold2-pytorch takes the mean over the MSA rows and then also divides by the
    masked count. The port reproduces this so trained weights behave the same. Without a mask
    the result is a plain mean.

## The Evoformer block

- **`PairwiseAttentionBlock`** is the pair stack. It applies the outer-product mean from the MSA
  (when one is given), then the outgoing and ingoing triangle multiplications, then triangle
  attention around the starting and ending nodes, each as a residual.
- **`MsaAttentionBlock`** is the MSA stack: row attention biased by the pair representation,
  then column attention.
- **`EvoformerBlock`** combines them with GEGLU transitions (`alphafold::FeedForward`). Its
  parameters are named `layer.0` to `layer.3`, as in PyTorch.

```rust
// dim, heads, dim_head, global_column_attn
let block = EvoformerBlock::new(dim, 4, 8, false, vb.pp("evoformer"))?;
let pair_mask = Tensor::ones((b, n, n), DType::U8, &dev)?;
let msa_mask = Tensor::ones((b, rows, n), DType::U8, &dev)?;
let (pair, msa) = block.forward(&pair, &msa, Some(&pair_mask), Some(&msa_mask))?;
```

Stack several blocks with `vb.pp("layers").pp(i)` prefixes to build a trunk. Not ported: the rest
of the full AlphaFold2 model (embeddings, recycling, templates and the structure-module heads).

## Invariant Point Attention

`InvariantPointAttention` mixes three kinds of logits:

- scalar attention over the single representation;
- point attention, between 3-D points that each residue places in its own frame;
- a pairwise bias.

The output is invariant to a global rigid motion of all the frames, which a property test
checks.

```rust
let mut cfg = IpaConfig::new(dim); // 8 heads, scalar dims 16, point dims 4, pairwise dim = dim
cfg.heads = 4;
let ipa = InvariantPointAttention::new(cfg.clone(), vb.pp("ipa"))?;

let single = Tensor::randn(0f32, 1., (b, n, dim), &dev)?;
let rotations = Tensor::eye(3, DType::F32, &dev)?.broadcast_as((b, n, 3, 3))?.contiguous()?;
let translations = Tensor::zeros((b, n, 3), DType::F32, &dev)?;
let mask = Tensor::ones((b, n), DType::U8, &dev)?;
let y = ipa.forward(&single, Some(&pair), &rotations, &translations, Some(&mask))?; // (b, n, dim)
```

Points are row vectors transformed as `p R + t`. Set `pairwise_repr_dim = None` to run without a
pair representation; then pass `None` for `pairwise`.

## IPA block and IPA transformer

- **`IpaBlock`** is IPA plus a ReLU feed-forward, each as a residual. It uses post-LayerNorm (as
  in AlphaFold2) or pre-LayerNorm.
- **`IpaTransformer`** stacks `depth` blocks. After each block, a linear layer predicts a
  quaternion update and a translation update for every frame. Frames start at the identity
  unless given.

```rust
// cfg, ff_mult, ff_num_layers, post_norm
let block = IpaBlock::new(cfg.clone(), 1, 3, true, vb.pp("ipa_block"))?;
let y = block.forward(&single, Some(&pair), &rotations, &translations, None)?;

// cfg, depth, predict_points
let structure = IpaTransformer::new(cfg, 3, true, vb.pp("structure"))?;
let out = structure.forward(&single, Some(&pair), None, None)?;
let (single_out, translations, quaternions) = &out; // (b, n, dim), (b, n, 3), (b, n, 4)
let points = structure.predict_points(&out)?; // (b, n, 3), in the global frame
```

The PyTorch `IPATransformer` also embeds tokens; this port doesn't, so pass embedded inputs.

### Quaternion helpers

The IPA transformer needs `ipa::quaternion_to_matrix` and `ipa::quaternion_multiply`, which follow
pytorch3d's conventions:

- quaternions have their real part first;
- matrices are applied to row vectors;
- products are flipped to a non-negative real part.

The parity fixtures replace pytorch3d with the same standard formulas, because pytorch3d has no
pip wheels. The helpers are also checked against the rotation algebra directly: the matrices are
orthonormal with determinant +1, and `R(a ⊗ b) = R(a) R(b)`.
