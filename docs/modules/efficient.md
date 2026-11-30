# Efficient attention

These modules make attention cheaper than the `O(n²)` of exact attention. Memory-efficient
attention gives the exact result. The others approximate it or restrict which tokens attend to
which.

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

| Module | Cost | Causal | Masks | Exact? |
|---|---|---|---|---|
| [Memory-efficient](#memory-efficient-attention) | `O(n²)` time, `O(n · bucket)` memory | ✅ | ✅ | yes |
| [Linear](#linear-attention) | `O(n · d²)` | ✅ | ✅ | no |
| [Performer](#performer-favor) | `O(n · features · d)` | ✅ | ✅ | no |
| [Linformer](#linformer) | `O(n · k)` | — | — | no |
| [Nyström](#nystromformer) | `O(n · landmarks)` | — | ✅ | no |
| [Local](#local-windowed-attention) | `O(n · window)` | ✅ | ✅ | within windows |
| [Fastformer](#fastformer) | `O(n · d)` | — | ✅ | no |
| [Memory-compressed](#memory-compressed-attention) | `O(n² / c)` | ✅ | ✅ | no |
| [ReLA](#rela) | `O(n²)` | ✅ | ✅ | different attention function |
| [Taylor series](#taylor-series-linear-attention) | `O(n · d³)` | ✅ | non-causal | no |
| [Long-Short](#long-short-transformer) | `O(n · (window + r · n / segment))` | ✅ | ✅ | no |
| [H-Transformer-1D](#h-transformer-1d) | `O(n)` | — | ✅ | no |
| [GAU / FLASH](#gau-and-flash) | `O(n²)` / `O(n · group)` | ✅ | ✅ | different attention function |
| [Agent attention](#agent-attention) | `O(n · agents)` | — | ✅ | no |

## Memory-efficient attention

Rabe & Staats 2021, `memory-efficient-attention-pytorch`. Queries and keys are processed in
buckets and combined with an online softmax, so the full attention matrix is never built. The
result equals standard attention, and a property test checks this.

```rust
// dim, heads, dim_head, causal, q_bucket_size, k_bucket_size
let attn = MemoryEfficientAttention::new(64, 8, 16, true, 8, 8, vb.pp("mem_eff"))?;
let y = attn.forward(&x, None)?;
```

The function `memory_efficient::memory_efficient_attention` works on per-head tensors.

## Linear attention

Shen 2018 and Katharopoulos 2020, `linear-attention-transformer`. In the non-causal mode,
queries are softmaxed over features and keys over the sequence, so the module computes
`Q (Kᵀ V)`. The causal mode uses `exp` key features with prefix sums.

```rust
let attn = LinearAttention::new(64, 8, 16, /* causal */ false, vb.pp("linear"))?;
```

## Performer (FAVOR+)

Choromanski 2020, `performer-pytorch`. Positive orthogonal random features approximate the
softmax kernel. `nb_features = None` uses performer-pytorch's default (`dim_head · ln(dim_head)`).

```rust
let mut attn = PerformerAttention::new(64, 8, 16, None, /* causal */ true, vb.pp("performer"))?;
let y = attn.forward(&x, None)?;
attn.redraw_projection()?; // new random features, as performer-pytorch's feature redraw
```

!!! info "Causal key stabiliser"

    By default, causal Performer keys aren't stabilised by a max over the whole sequence. In
    performer-pytorch they are, which lets future tokens affect past outputs.
    `attn.fast_attention_mut().set_causal_key_stabilizer(performer::Stabilizer::PerSequence)` restores the
    PyTorch behaviour. See [Differences from PyTorch](../deviations.md#deliberate-deviations).

The projection matrix is stored as `fast_attention.projection_matrix`, as in the PyTorch buffer,
so a checkpoint's features can be loaded.

## Linformer

Wang 2020, `linformer`. Keys and values are projected along the sequence axis from `seq_len`
down to `k`. Inputs can be at most `seq_len` long. The module has no causal mode and no masks.

```rust
// dim, seq_len, k, heads, dim_head, share_kv
let attn = LinformerAttention::new(64, 16, 8, 8, 8, false, vb.pp("linformer"))?;
let y = attn.forward(&x, None)?;
```

## Nyströmformer

Xiong 2021, `nystrom-attention`. The softmax matrix is approximated from `num_landmarks`
segment-mean landmarks with an iterative Moore–Penrose pseudo-inverse. An optional depthwise-conv
residual is added on the values. If needed, the sequence is padded at the front to a multiple of
the landmark count.

```rust
// dim, heads, dim_head, num_landmarks, pinv_iterations, residual, residual_conv_kernel
let attn = NystromAttention::new(64, 8, 16, 4, 6, true, 33, vb.pp("nystrom"))?;
```

## Local (windowed) attention

Beltagy 2020, `local-attention`. The sequence is split into windows of `window_size`. Each window
attends to itself, `look_backward` previous windows and (non-causal only) `look_forward`
following windows. With `exact_windowsize` (the `LocalMHA` default), each query sees exactly
`window_size · look_backward` keys behind it (and `window_size · look_forward` ahead) instead of
whole neighbouring windows.

```rust
let cfg = LocalAttentionConfig::new(4, /* causal */ true).look_backward(1);
let attn = LocalMHA::new(64, 8, 16, cfg, /* rotary */ true, vb.pp("local"))?;
let y = attn.forward(&x, None)?;
```

Rotary here uses local-attention's half-split layout, with positions counted inside each
look-around window. For inputs that aren't a multiple of the window size, the padded tail is
always masked.

## Fastformer

Wu 2021, `fast-transformer-pytorch`. Additive attention pools the queries into a global query,
which modulates the keys. These are pooled into a global key, which modulates the values. The
cost is linear in the sequence length.

```rust
let attn = Fastformer::new(64, 8, 16, /* rotary */ false, vb.pp("fastformer"))?;
```

## Memory-compressed attention

Liu 2018, `memory-compressed-attention`. Keys and values are compressed along the sequence by a
strided grouped convolution, and a learned null key/value is prepended. As in the PyTorch code,
logits are scaled by `dim^-0.5`. `dim` must be divisible by `heads`.

```rust
// dim, heads, causal, compression_factor
let attn = MemoryCompressedAttention::new(64, 8, true, 2, vb.pp("mca"))?;
```

The PyTorch key mask is inverted; this port fixes it (see
[Differences from PyTorch](../deviations.md#deliberate-deviations)).

## ReLA

Zhang 2021, `rela-transformer`. Softmax is replaced by `relu` (optionally squared), and each
head's output is normalised with a gated RMSNorm. The input is pre-normalised.

```rust
// dim, heads, dim_head, causal, num_memory_kv, relu_squared
let attn = ReLA::new(64, 8, 16, true, 0, false, vb.pp("rela"))?;
```

## Taylor-series linear attention

The "Based" feature map (Arora 2024), `taylor-series-linear-attention`. `exp(q·k)` is replaced by
its second-order Taylor expansion, written as a dot product of feature maps, which makes
attention linear in the sequence length.

```rust
let mut cfg = TaylorConfig::new(64, 4, 8);
cfg.causal = true;
cfg.rotary_emb = true;
let attn = TaylorSeriesLinearAttn::new(cfg, vb.pp("taylor"))?;
let y = attn.forward(&x, None)?;
```

Further options are `one_headed_kv`, `gate_value_heads`, `prenorm`, `shift_tokens` and
`remove_even_power_dups`. The causal path is computed with prefix sums. The PyTorch causal path
needs a CUDA kernel, so this path is tested against the non-causal module on every prefix rather
than against PyTorch.

## Long-Short Transformer

Zhu 2021, `long-short-transformer`. Each query attends to a local window (its own and the
neighbouring windows) plus `r` global tokens per segment. The global tokens come from a learned
dynamic projection of the keys. `segment_size` must divide `window_size`; in causal mode, `r` must
be smaller than `segment_size`.

```rust
// dim, heads, dim_head, causal, window_size, segment_size, r
let attn = LongShortAttention::new(64, 8, 16, true, 8, 4, 1, vb.pp("long_short"))?;
```

## H-Transformer-1D

Zhu & Soricut 2021, `h-transformer-1d`. The sequence is padded to a power of two and coarsened
into a pyramid. Each level attends within `block_size` blocks, and the levels are summed. The
module is non-causal, and the padded length must be at least `4 · block_size`.

```rust
// dim, heads, dim_head, block_size, rotary
let attn = HAttention1D::new(64, 8, 16, 4, false, vb.pp("h_attn"))?;
```

## GAU and FLASH

Hua 2022, `FLASH-pytorch`. `Gau` is a single-head gated attention unit with squared-ReLU (or
Laplace) attention over the whole sequence. `Flash` adds mixed-chunk attention: quadratic
attention within groups of `group_size` tokens, plus linear attention across groups. Both add
their input back (`+ x`), as the PyTorch modules do.

```rust
// dim, query_key_dim, expansion_factor, add_residual, causal, laplace_attn_fn, norm
let gau = Gau::new(64, 32, 2.0, true, true, false, FlashNorm::LayerNorm, vb.pp("gau"))?;

let mut cfg = FlashConfig::new(64, /* group_size */ 8, /* query_key_dim */ 32);
cfg.causal = true;
cfg.rotary_dim = Some(16);
let flash = Flash::new(cfg, vb.pp("flash"))?;
let y = flash.forward(&x, None)?;
```

## Agent attention

Han 2023, `agent-attention-pytorch`. A small set of learned agent tokens first gathers information
from the keys and values; then the queries read from the agents. Options are talking heads on
both attention maps and a per-head sigmoid output gate.

```rust
// dim, num_agent_tokens, heads, dim_head, talking_heads, gate
let attn = AgentSelfAttention::new(64, 4, 8, 16, true, true, vb.pp("agent"))?;
let y = attn.forward(&x, None)?;
let (y, agents) = attn.forward_with_agents(&x, None, None)?; // also returns the agent tokens
```
