# Concepts

## The `SelfAttention` trait

```rust
pub trait SelfAttention {
    /// `x`: `(b, n, dim)`; `mask`: optional `(b, n)` u8 keep-mask (1 = attend, 0 = ignore).
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor>;
}
```

Every module that maps a sequence to a sequence of the same shape implements it, so they can be
swapped behind `&dyn SelfAttention` or a generic `T: SelfAttention`:

```rust
fn encode(layers: &[Box<dyn SelfAttention>], x: &Tensor) -> candle_core::Result<Tensor> {
    let mut x = x.clone();
    for layer in layers {
        x = (layer.forward(&x, None)? + &x)?; // residual
    }
    Ok(x)
}
```

Modules whose inputs don't fit that shape have their own `forward` instead. These include axial
attention over N-D tensors, Segformer over feature maps, IPA with its rigid frames and the AlphaFold2
pair stack. Several modules have both: `forward` for the common case, plus a fuller method for
the rest:

| Method | What it adds |
|---|---|
| `Attention::forward_with_context(x, context, mask)` | cross-attention to a `context` |
| `PerceiverAttention::forward_with_context(x, context, mask, inverted)` | cross-attention, inverted (slot-style) attention |
| `AgentSelfAttention::forward_with_agents(x, mask, agents)` | returns the agent tokens; can override them |
| `InfiniAttention::forward_segment(s)` | carries the compressive memory between calls |
| `BlockRecurrentAttention::forward_block(s)` | carries the XL memory and recurrent states |
| `LshSelfAttention::forward_with_rotations(x, mask, rotations)` | explicit LSH hash rotations |

## Shapes

- Sequence inputs are `(batch, seq, dim)`; outputs have the same shape.
- `heads × dim_head` is the inner width. It need not equal `dim`; the output projection maps back
  to `dim`.
- Inside modules, per-head tensors are `(batch, heads, seq, dim_head)`.
  [`utils::split_heads`](modules/building-blocks.md#utilities) and `merge_heads` convert between
  the two.

## Masks

A mask is a `u8` tensor, `1` = keep, `0` = ignore. For sequence modules it is `(batch, seq)` and
masks **keys**: no query attends to a masked position. What happens at masked *query* positions
follows the PyTorch module:

- `mha::Attention` in self-attention mode zeroes the outputs at masked positions, as
  x-transformers does. A query whose keys are all masked outputs zeros rather than NaN.
- AlphaFold2 modules hide masked queries and keys alike.
- Perceiver does not mask its outputs.
- Most other modules compute an output at masked positions that you should discard.

Masked positions never influence kept positions, and the property tests check this for every
module with masks. The exception is the content-routed modules: there a masked token can still
change *which* tokens share a bucket (see [Content-based routing](deviations.md#content-based-routing)).

`utils::MASK_VALUE` (`-1e30`) is the logit used for masked entries.

## Causality

Modules with a `causal` option let position `i` attend only to positions `≤ i`. The property
tests check this by changing the future tokens after several split points (some inside blocks
and windows) and requiring the past outputs to stay the same.

Routing attention and Reformer's LSH path are an exception. Their causal masks apply inside each
cluster or chunk, but the clustering itself looks at the whole sequence, so they are not strictly
causal. This is also how the PyTorch modules behave.

## Parameter names

Parameters are named after the PyTorch `state_dict` of the reference module: `to_q`, `to_kv`,
`to_out`, `norm`, `gating`, …. With a `VarBuilder` over a converted checkpoint, `Module::new(...,
vb.pp("layers.0.attn"))` loads the weights that PyTorch stores under `layers.0.attn.*`. See
[Checkpoints](checkpoints.md).

## Conventions matched to lucidrains

--8<-- "README.md:conventions"

## Initialisation

Initialisation only matters when training from scratch; loading a checkpoint replaces every
parameter.

On a fresh `VarMap`, linear and conv layers use candle's default initialisers. Several
parameters that PyTorch gives specific starting values get the same values here: norm gains of 1,
Infini-attention's head gates at 10, IPA's point weights at `softplus⁻¹(1)`, normal-initialised
memory key/values and latents.

Others keep candle's defaults where PyTorch overrides them:

- `mha::Attention`'s talking-heads matrices (x-transformers: identity; here zeros);
- Native Sparse Attention's gate biases (PyTorch: `[-2, -2, 2]`);
- AlphaFold2's gating layers (PyTorch: weight 0, bias 1);
- the zero-initialised last feed-forward layer.

If you train from scratch and need PyTorch's starting point, set these yourself.

## Determinism

Modules that use randomness take a seed and give the same output on every call:

- Performer draws its orthogonal random features from a seed (`FastAttention::new(.., seed, ..)`).
  `redraw_projection` draws new ones.
- Reformer's LSH rotations come from `LshConfig::hash_seed`, or are passed explicitly to
  `forward_with_rotations`. PyTorch draws new ones on every call.
