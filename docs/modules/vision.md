# Vision and video

These modules attend over images, feature maps and video. Their inputs aren't flat sequences, so
they have their own `forward` methods instead of `SelfAttention`.

!!! note "Setup used by the examples on this page"

    ```rust
    use attention_rs::prelude::*;
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{VarBuilder, VarMap};

    let dev = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
    ```

## Axial attention

Ho 2019, `axial-attention`. Full self-attention runs along one axis of an N-D tensor at a time,
with the other axes folded into the batch. The per-axis results are summed
(`sum_axial_out = true`) or applied one after another.

```rust
// dim, num_dimensions, heads, dim_head (None = dim / heads), dim_index, sum_axial_out
let attn = AxialAttention::new(32, 2, 4, None, -1, true, vb.pp("axial"))?;
let image = Tensor::randn(0f32, 1., (2, 8, 8, 32), &dev)?; // (b, h, w, c), channels last
let y = attn.forward(&image)?;

// channels first, (b, c, h, w): the feature dim is at index 1
let attn_cf = AxialAttention::new(32, 2, 4, None, 1, true, vb.pp("axial_cf"))?;
let y = attn_cf.forward(&image.permute((0, 3, 1, 2))?.contiguous()?)?;
```

For video, set `num_dimensions = 3` and pass a `(b, t, h, w, c)` tensor. For the gated axial
attention of AlphaFold2, see [`AlphaFoldAxialAttention`](alphafold.md#axial-and-triangle-attention).

## Segformer efficient self-attention

Xie 2021, `segformer-pytorch`. The module works on a channels-first feature map. Queries come from
a 1×1 conv and keys/values from a strided `r × r` conv, so `h·w` queries attend to
`(h/r)·(w/r)` keys.

```rust
// dim, heads, reduction_ratio
let attn = EfficientSelfAttention::new(32, 4, 2, vb.pp("segformer"))?;
let fmap = Tensor::randn(0f32, 1., (2, 32, 8, 8), &dev)?; // (b, dim, h, w)
let y = attn.forward(&fmap)?; // (b, dim, h, w)
```

## TimeSformer divided space-time attention

Bertasius 2021, `TimeSformer-pytorch`. The input is a CLS token followed by `frames × patches`
tokens in frame-major order. The CLS token attends to every token. Each patch token attends to
the CLS token plus either the same patch in every frame (time) or every patch in its own frame
(space). A TimeSformer block applies time attention, then space attention.

```rust
let attn_time = DividedSpaceTimeAttention::new(32, 4, 8, vb.pp("time"))?;
let attn_space = DividedSpaceTimeAttention::new(32, 4, 8, vb.pp("space"))?;
let (frames, patches) = (4, 9);
let video = Tensor::randn(0f32, 1., (2, 1 + frames * patches, 32), &dev)?;
let video = (attn_time.forward(&video, frames, DividedAxis::Time)? + &video)?;
let video = (attn_space.forward(&video, frames, DividedAxis::Space)? + &video)?;
```

The full model's rotary embeddings and frame masks aren't ported.
