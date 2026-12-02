# Frontier & programmable attention

Modern 2024–2026 attention architectures and programmable sparse/serving engines included in
`attention-rs`, all supporting `F16`/`BF16` mixed precision and verified `backward()` autograd.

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

## Differential Attention

*Ye et al., Microsoft 2024 — "Differential Transformer"* · `diff_attn::DifferentialAttention`

Splits queries and keys into pairs $(Q_1, Q_2)$ and $(K_1, K_2)$ and subtracts two separate
softmax attention maps to cancel common-mode attention noise:

$$\text{DiffAttn}(X) = \big(\text{softmax}(Q_1 K_1^T / \sqrt{d}) - \lambda \cdot \text{softmax}(Q_2 K_2^T / \sqrt{d})\big)\,V$$

where $\lambda = \exp(\lambda_{q1}\cdot\lambda_{k1}) - \exp(\lambda_{q2}\cdot\lambda_{k2}) + \lambda_{\text{init}}(l)$
and $\lambda_{\text{init}}(l) = 0.8 - 0.6\exp(-0.3\,l)$, followed by per-head RMSNorm scaled by
$(1 - \lambda_{\text{init}})$. Supports GQA (`KvRepeatLayout`), RoPE scaling, causal masking,
padding masks, and `CachedAttention` (`KvCache`).

```rust
let diff = DifferentialAttention::new(
    DiffAttentionConfig::new(64, 4, 8)
        .kv_heads(2)
        .causal(true)
        .rotary(true)
        .layer_idx(3),
    vb.pp("diff"),
)?;
let y = diff.forward(&x, None)?; // (2, 16, 64)

let mut cache = diff.new_cache(256)?;
let step = diff.forward_cached(&x.narrow(1, 0, 1)?, None, &mut cache)?;
```

## Gated DeltaNet & Gated Linear Attention (GLA)

*Yang et al., 2024/2025 — "Gated Linear Attention" & "Gated Delta Networks"* · `gated_delta::GatedDeltaNet`

Maintains a fixed-size per-head associative memory state $S \in \mathbb{R}^{d_k \times d_v}$ with
a data-dependent forget gate $\alpha_t \in (0, 1)$ and delta learning rate $\beta_t \in (0, 1)$:

- **Gated DeltaNet (`use_delta_rule = true`):**
  $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - \alpha_t S_{t-1}^T k_t)^T$
- **Gated Linear Attention (`GatedDeltaConfig::gla`):**
  $S_t = \alpha_t S_{t-1} + \beta_t k_t v_t^T$

Runs in `O(n · d²)` time and constant `O(d²)` memory via `CachedAttention` (`GatedDeltaCache`),
with L2-normalized Q/K, per-head RMSNorm, and a SiLU output gate.

```rust
let deltanet = GatedDeltaNet::new(GatedDeltaConfig::new(64, 4, 16), vb.pp("gdn"))?;
let gla = GatedDeltaNet::new(GatedDeltaConfig::gla(64, 4, 16), vb.pp("gla"))?;

let y = deltanet.forward(&x, None)?;
let mut state = deltanet.new_cache(0)?;
let y_tok = deltanet.forward_cached(&x.narrow(1, 0, 1)?, None, &mut state)?;
```

## MMDiT Joint Multimodal Attention

*Esser et al., 2024 — SD3 / Flux* · `mmdit::MmDitAttention`

Dual-stream joint bidirectional attention over two modalities (e.g., text tokens `stream_a` and
image patches `stream_b`) with independent Q/K/V and output projections, per-stream QK-RMSNorm,
optional 2D axial RoPE on the spatial stream (`rotary_2d_dim`), and per-stream padding masks.

```rust
let mmdit = MmDitAttention::new(
    MmDitConfig::new(48, 64, 4, 16).qk_norm(true).rotary_2d_dim(16),
    vb.pp("mmdit"),
)?;
let text = Tensor::randn(0f32, 1., (2, 10, 48), &dev)?;
let image = Tensor::randn(0f32, 1., (2, 16, 64), &dev)?; // 4 × 4 grid
let (out_text, out_image) = mmdit.forward(&text, &image, None, None, Some((4, 4)))?;
```

## FlexAttention (`BlockMask` + `ScoreMod`)

*`flex::flex_attention`*

Programmable block-sparse tiled online-softmax attention. Completely skips `TileKind::Empty`
blocks, runs `TileKind::Full` blocks unmasked, and caches `TileKind::Partial` tile masks on-device
for reuse across layers.

```rust
let mask = BlockMask::streaming_llm(128, 128, 4, 32, 32, 32)?;
let out = flex_attention(
    &q, &k, &v,
    &mask,
    &ChainMod(AlibiMod::new(8), SoftcapMod::new(50.0)),
    &FlexOptions::default(),
)?;
```

See [Production serving & kernels](../serving.md) for `PagedAttention`, `varlen`, `FlashDecoding`,
`MlaCache` matrix absorption, and `QuantizedKvCache`.
