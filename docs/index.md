---
hide:
  - navigation
  - toc
---

<div class="ar-hero" markdown="0">
  <div class="ar-eyebrow">Rust 2024 · candle 0.11 · 124/124 PyTorch Parity (~1e-7)</div>
  <h1>Every modern attention mechanism, <span class="ar-gradient-text">built for Rust.</span></h1>
  <p class="ar-hero-sub">
    38+ paper-exact architectures, 5 production KV caches, FlashAttention-2 &amp; Metal SDPA,
    verified autograd, and a drag-and-drop AutoTransformer Studio — shipped as a single zero-Python binary.
  </p>
  <div class="ar-cta-row">
    <a class="ar-cta ar-cta--primary" href="studio/">🧩 Launch AutoTransformer Studio →</a>
    <a class="ar-cta" href="visualizer/">🔬 Explore 42 Mechanisms Live</a>
    <a class="ar-cta" href="models/">🗺️ Real-World Model Atlas (28)</a>
    <a class="ar-cta" href="getting-started/">⚡ 5-Minute Quickstart</a>
  </div>
  <div class="ar-kpis">
    <div class="ar-kpi">
      <strong>124 / 124</strong>
      <span>PyTorch parity fixtures (~1e-7 rel.)</span>
    </div>
    <div class="ar-kpi">
      <strong>13.9× faster</strong>
      <span>Chunkwise causal linear vs PyTorch CPU</span>
    </div>
    <div class="ar-kpi">
      <strong>170+ tests</strong>
      <span>Incl. finite-diff backward() &amp; F16/BF16</span>
    </div>
    <div class="ar-kpi">
      <strong>2 crates</strong>
      <span>Minimal dep graph (candle-core + nn)</span>
    </div>
  </div>
</div>

## Start playing in 10 seconds — zero install, 100% offline

<div class="ar-cards" markdown="0">
  <a class="ar-card" href="studio/">
    <div class="ar-card-icon">🧩</div>
    <h3>AutoTransformer Studio</h3>
    <p>Drag-and-drop Text, Image, Audio, Video, or Multimodal Transformers, auto-pick optimal attention for your GPU, and download a 1-click Google Colab notebook.</p>
    <div class="ar-card-link">Design a model in 3 steps →</div>
  </a>
  <a class="ar-card" href="visualizer/">
    <div class="ar-card-icon">🔬</div>
    <h3>42-Mechanism Attention Explorer</h3>
    <p>Type your own sentence, drag temperature τ, inspect BertViz token arcs, compare any two mechanisms side-by-side, or beat a streak in Quiz Mode.</p>
    <div class="ar-card-link">Open interactive lab →</div>
  </a>
  <a class="ar-card" href="models/">
    <div class="ar-card-icon">🗺️</div>
    <h3>Real-World Model Atlas</h3>
    <p>Inspect what Amazon Ergo 1.1T, DeepSeek-V3/R1, Llama 3.1/4, Qwen3-Next, Gemma 3, gpt-oss, FLUX.1, and AlphaFold2 ship with — plus a live 4K–1M KV calculator.</p>
    <div class="ar-card-link">Compare 28 frontier models →</div>
  </a>
</div>

## The contrast: why ML engineers switch

<div class="ar-contrast" markdown="0">
  <div class="ar-contrast-col ar-contrast-col--before">
    <h3>Without attention-rs</h3>
    <ul>
      <li><strong>2–4 GB Python containers</strong> dragged into every inference deployment.</li>
      <li><strong>Silent layout &amp; precision bugs:</strong> GQA interleaved vs contiguous, RoPE half-split mismatches, <code>F16</code> <code>-1e9</code> NaN explosions.</li>
      <li><strong>Rebuilding serving primitives from scratch:</strong> KV caches, sliding windows, INT8 KV, MLA absorption, PagedAttention, ragged varlen.</li>
      <li><strong>Unverified autograd:</strong> silent dropped gradients on non-differentiable fused softmax ops.</li>
      <li><strong>Toy Rust snippets</strong> that stop at basic <code>Q @ Kᵀ</code> and crawl on long contexts.</li>
    </ul>
  </div>
  <div class="ar-contrast-col ar-contrast-col--after">
    <h3>With attention-rs</h3>
    <ul>
      <li><strong>Single native Rust binary</strong> — <code>default-features = false</code> depends <em>only</em> on <code>candle-core</code> + <code>candle-nn</code>.</li>
      <li><strong>124/124 PyTorch parity fixtures</strong> (~1e-7), explicit <code>AttentionConfig::huggingface</code>, <code>F32</code>-accumulated softmax/norms, zero library panics.</li>
      <li><strong>5 drop-in caches + vLLM PagedAttention:</strong> <code>KvCache</code>, <code>SlidingWindowCache</code> + sinks, zero-decompression <code>MlaCache</code>, INT8 <code>QuantizedKvCache</code>, <code>RecurrentCache</code>, COW <code>PagedKvPool</code>.</li>
      <li><strong>Finite-difference verified <code>backward()</code></strong> across 8 core modules + <code>FlexAttention</code>, CUDA FlashAttn-2 &amp; Apple Metal SDPA.</li>
      <li><strong>86.6× faster causal linear scan</strong> (160.9 ms vs PyTorch’s 2,237.2 ms at <code>n = 4096</code>).</li>
    </ul>
  </div>
</div>

!!! note "Parity notes & reproducible benchmarks"

    Every deliberate difference from upstream PyTorch (bugs fixed vs. bugs preserved for checkpoint
    compatibility) is documented in [Differences from PyTorch](deviations.md). Full Rust vs.
    PyTorch timings — covering chunkwise causal linear wins, small-`n` GPU dispatch, and dense
    eager `f32` baselines — are published in [Benchmarks](benchmarks.md).

## Go from curious to deployed in 3 tiny steps

<div class="ar-steps" markdown="0">
  <div class="ar-step">
    <div class="ar-step-num">STEP 1 · 10 SECONDS</div>
    <h3>Explore or Design Visually</h3>
    <p>Open the <a href="studio/">AutoTransformer Studio</a> or <a href="visualizer/">Attention Explorer</a> — zero install, works completely offline in your browser.</p>
  </div>
  <div class="ar-step">
    <div class="ar-step-num">STEP 2 · 60 SECONDS</div>
    <h3>Verify Locally (Zero Python)</h3>
    <p>Clone the repo and run <code>cargo test</code> to verify 42+ core, cache, mixed-precision, and autograd tests in pure Rust — or click <strong>Open in Colab</strong>.</p>
  </div>
  <div class="ar-step">
    <div class="ar-step-num">STEP 3 · 5 MINUTES</div>
    <h3>Drop Into Production</h3>
    <p>Use <code>AttentionConfig::huggingface</code> + <code>KvCache</code> / <code>PagedKvPool</code>, or load trained weights with zero-copy <code>MmapBundle</code>.</p>
  </div>
</div>

```rust
use attention_rs::prelude::*;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};

let dev = Device::Cpu;
let vm = VarMap::new();
let vb = VarBuilder::from_varmap(&vm, DType::BF16, &dev);

// Llama-3 / Qwen / Mistral compatible GQA + RoPE scaling + pre-allocated KV cache
let attn = Attention::new(
    AttentionConfig::huggingface(512, 8, 64)
        .kv_heads(2)
        .rotary_theta(500_000.0)
        .rotary_scaling(RopeScaling::llama3(8.0, 8192)),
    vb.pp("self_attn"),
)?;

let mut cache = attn.new_cache(2048)?;
let prefill = attn.forward_cached(&prompt, None, &mut cache)?; // (1, 128, 512)
let decoded = attn.forward_cached(&next_tok, None, &mut cache)?; // zero-copy KV update
```

## Pick your attention in 10 seconds

| Goal | Recommended module | Guide |
|---|---|---|
| **Llama / Mistral / Qwen / Gemma serving** | `mha::Attention` (`AttentionConfig::huggingface`) + `KvCache` / `PagedKvPool` | [Production serving & kernels](serving.md) |
| **1M-context hybrid local/global (Amazon Ergo)** | `mha::Attention` (`SlidingWindowCache` + NoPE global + `qk_norm`) | [Real-world model atlas](models.md) |
| **Tiny KV cache for long contexts** | `mha::Attention` (MLA) + `MlaCache` (zero-decompression) or `QuantizedKvCache` | [Multi-head attention](modules/mha.md) |
| **Custom sparsity without custom CUDA** | `flex::flex_attention` (`BlockMask` + `ScoreMod`) | [Frontier & programmable](modules/frontier.md) |
| **Noise-cancelling retrieval** | `diff_attn::DifferentialAttention` | [Frontier & programmable](modules/frontier.md) |
| **Constant-memory linear / hybrid LLM** | `gated_delta::GatedDeltaNet`, `linear::LinearAttention`, `infini::InfiniAttention` | [Efficient](modules/efficient.md) · [Frontier](modules/frontier.md) |
| **Multimodal diffusion (SD3 / FLUX)** | `mmdit::MmDitAttention` + `RotaryEmbedding2D` | [Frontier & programmable](modules/frontier.md) |
| **Train & deploy in Rust or Google Colab** | `auto::AutoTransformer` + `ATDS v1` dataset standard | [AutoTransformer Studio](studio.md) |
| **Train in PyTorch, serve as 1 Rust binary** | `attention_rs_bridge` + zero-copy `MmapBundle` | [From PyTorch to Rust](bridge.md) |

## Implemented

--8<-- "README.md:implemented"
