---
hide:
  - navigation
  - toc
---

<div class="ar-hero" markdown="0">
  <div class="ar-eyebrow">Open-Source · Rust 2024 · candle 0.11 · 124/124 PyTorch Parity (~1e-7)</div>
  <h1>Ship frontier attention in Rust <span class="ar-gradient-text">in 5 minutes, not 5 months.</span></h1>
  <p class="ar-hero-sub">
    Stop maintaining 3 GB Python containers or debugging silent GQA, RoPE, and KV-cache bugs from
    scratch. Get <strong>38+ paper-exact attention architectures</strong>, <strong>5 production KV
    caches</strong>, <strong>CUDA FlashAttention-2 &amp; Metal SDPA</strong>, and a
    <strong>drag-and-drop AutoTransformer Studio</strong> with 1-click Google Colab training — all
    in one zero-Python Rust crate.
  </p>
  <div class="ar-cta-row">
    <a class="ar-cta ar-cta--primary" href="studio/">🧩 Launch AutoTransformer Studio →</a>
    <a class="ar-cta" href="visualizer/">🔬 Explore 42 Mechanisms Live</a>
    <a class="ar-cta" href="models/">🗺️ Compare 28 Real Models</a>
    <a class="ar-cta" href="getting-started/">⚡ 5-Min Quickstart</a>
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
      <span>Finite-diff backward() &amp; F16/BF16 safe</span>
    </div>
    <div class="ar-kpi">
      <strong>10 sec → 5 min</strong>
      <span>From browser design to trained .safetensors</span>
    </div>
  </div>
</div>

## Everything included in one crate (what normally takes 4–6 months to build)

<div class="ar-stack" markdown="0">
  <div class="ar-stack-item">
    <div class="ar-stack-num">01</div>
    <div class="ar-stack-body">
      <h3>38+ Paper-Exact Attention Architectures Behind One Trait</h3>
      <p>Llama-3/4 GQA &amp; iRoPE, Amazon Ergo 3:1 SWA+NoPE, DeepSeek-V3 MLA &amp; NSA, Qwen3-Next Gated DeltaNet, Microsoft Diff Attention, FLUX/SD3 MMDiT, FlexAttention, AlphaFold2 Evoformer + 3D IPA, and 25+ classic lucidrains mechanisms.</p>
    </div>
    <span class="ar-stack-tag">Saves 10–16 weeks</span>
  </div>
  <div class="ar-stack-item">
    <div class="ar-stack-num">02</div>
    <div class="ar-stack-body">
      <h3>Complete Production Serving &amp; Kernel Stack</h3>
      <p>5 drop-in caches (<code>KvCache</code>, <code>SlidingWindowCache</code> + StreamingLLM sinks, zero-decompression <code>MlaCache</code>, INT8 <code>QuantizedKvCache</code>, constant-RAM <code>RecurrentCache</code>), vLLM COW <code>PagedKvPool</code>, ragged <code>varlen</code>, CUDA FlashAttention-2, Metal SDPA, and split-K <code>FlashDecoding</code>.</p>
    </div>
    <span class="ar-stack-tag">Saves 4–8 weeks</span>
  </div>
  <div class="ar-stack-item">
    <div class="ar-stack-num">03</div>
    <div class="ar-stack-body">
      <h3>AutoTransformer Studio + Standardized ATDS v1 Multimodal Framework</h3>
      <p>Drag-and-drop Text, Image, Audio, Video, or Multimodal Transformers, standardize datasets in 1 line (<code>manifest.json</code> + <code>.safetensors</code>), export a 1-click Google Colab <code>.ipynb</code>, and train, evaluate, fine-tune (with frozen layers), and deploy in pure Rust.</p>
    </div>
    <span class="ar-stack-tag">Saves 2–4 weeks</span>
  </div>
  <div class="ar-stack-item ar-stack-item--bonus">
    <div class="ar-stack-num">B1</div>
    <div class="ar-stack-body">
      <h3>Included Bonus · 42-Mechanism Offline Attention Explorer</h3>
      <p>Zero-dependency browser lab with live custom sentences, temperature τ slider, BertViz token arcs, side-by-side Compare Mode, and Quiz Mode. Runs 100% offline with no server.</p>
    </div>
    <span class="ar-stack-tag">Free · Offline HTML</span>
  </div>
  <div class="ar-stack-item ar-stack-item--bonus">
    <div class="ar-stack-num">B2</div>
    <div class="ar-stack-body">
      <h3>Included Bonus · 28-Model Real-World Attention Atlas &amp; Live 4K–1M KV Simulator</h3>
      <p>Inspect Amazon Ergo 1.1T, DeepSeek-V3/R1, Llama 3.1/4, Qwen3-Next, Gemma 3, gpt-oss, FLUX.1 &amp; AlphaFold2 — simulate KV VRAM live and copy their exact <code>attention-rs</code> Rust config in one click.</p>
    </div>
    <span class="ar-stack-tag">Free · Offline HTML</span>
  </div>
  <div class="ar-stack-item ar-stack-item--bonus">
    <div class="ar-stack-num">B3</div>
    <div class="ar-stack-body">
      <h3>Included Bonus · Zero-Copy PyTorch → Rust Bridge (MmapBundle)</h3>
      <p>Train any of 23 sequence modules in PyTorch with full Python tooling, export one <code>.safetensors</code> bundle, and memory-map load it into a single Rust binary in 2 lines.</p>
    </div>
    <span class="ar-stack-tag">23/23 verified E2E</span>
  </div>
</div>

## Try any of the 3 interactive labs right now — zero install

<div class="ar-cards" markdown="0">
  <a class="ar-card" href="studio/">
    <div class="ar-card-icon">🧩</div>
    <h3>AutoTransformer Studio</h3>
    <p>3-step drag-and-drop AutoML for Text, Image, Audio, Video &amp; Multimodal models with 1-click Google Colab notebook export.</p>
    <div class="ar-card-link">Design &amp; export in 60 sec →</div>
  </a>
  <a class="ar-card" href="llm-friendly/">
    <div class="ar-card-icon">🤖</div>
    <h3>Local CPU LLM Control</h3>
    <p>Drive training, fine-tuning, <code>.safetensors</code> saving, and HTTP serving using text only from a tiny 0.5B–3B CPU LLM (Ollama / llama.cpp / CPU Colab).</p>
    <div class="ar-card-link">Run zero-code on CPU →</div>
  </a>
  <a class="ar-card" href="visualizer/">
    <div class="ar-card-icon">🔬</div>
    <h3>42-Mechanism Explorer</h3>
    <p>Type your own words, slide temperature τ, compare two architectures side-by-side, or challenge your team in Quiz Mode.</p>
    <div class="ar-card-link">Open interactive lab →</div>
  </a>
  <a class="ar-card" href="models/">
    <div class="ar-card-icon">🗺️</div>
    <h3>28-Model Attention Atlas</h3>
    <p>See why DeepSeek-V3 MLA and Amazon Ergo 3:1 SWA+NoPE use ~4.8× less KV RAM than Llama 3.1 70B at 128K context.</p>
    <div class="ar-card-link">Simulate 4K–1M KV live →</div>
  </a>
</div>

## Every reason Rust ML projects stall — solved upfront

<div class="ar-obstacles" markdown="0">
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if the math drifts silently from PyTorch?”</div>
    <div class="ar-obstacle-a">124/124 automated parity fixtures load real PyTorch weights and assert <code>max |rust − torch| ≤ 1e-5 + 1e-4·max|torch|</code> (observed <code>~1e-7</code> relative).</div>
  </div>
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if F16/BF16 explodes to NaN in production?”</div>
    <div class="ar-obstacle-a">Every core module runs <code>F32</code>-accumulated softmax, online-softmax, and norms with <code>F16</code>-safe mask clamping — verified by dedicated mixed-precision tests.</div>
  </div>
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if backward() drops gradients silently?”</div>
    <div class="ar-obstacle-a">Automatically routes around non-differentiable fused softmax when <code>track_op()</code> is active — verified by central finite-difference gradient tests across 8 core modules.</div>
  </div>
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if I don’t have a local GPU to train?”</div>
    <div class="ar-obstacle-a">Click <strong>Download 1-Click Colab (.ipynb)</strong> in the Studio to run ATDS v1 data prep, Rust CUDA/CPU training, fine-tuning, and <code>.safetensors</code> export on Google Colab.</div>
  </div>
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if preparing multimodal data for Rust is painful?”</div>
    <div class="ar-obstacle-a"><code>ATDS v1</code> standardizes Text, Image, Audio, Video &amp; Multimodal datasets into <code>manifest.json</code> + <code>.safetensors</code> via 1-line Python templates — zero pickle, zero glue code.</div>
  </div>
  <div class="ar-obstacle">
    <div class="ar-obstacle-q">“What if adding this bloats my Rust binary?”</div>
    <div class="ar-obstacle-a"><code>default-features = false</code> depends <strong>only</strong> on <code>candle-core</code> and <code>candle-nn</code>. Zero Python, zero C++ runtime, zero library <code>unwrap()</code> panics.</div>
  </div>
</div>

## The contrast: before vs. with `attention-rs`

<div class="ar-contrast" markdown="0">
  <div class="ar-contrast-col ar-contrast-col--before">
    <h3>The hard way (DIY or Python containers)</h3>
    <ul>
      <li><strong>2–4 GB Python/PyTorch containers</strong> and slow cold starts on every deploy.</li>
      <li><strong>Weeks lost hunting silent bugs:</strong> GQA interleaved vs contiguous, RoPE layout mismatches, <code>F16</code> <code>-1e9</code> NaNs.</li>
      <li><strong>Rebuilding infra per project:</strong> KV caches, sliding windows, INT8 KV, MLA absorption, PagedAttention, ragged varlen.</li>
      <li><strong>Naive <code>O(n²)</code> causal linear loops</strong> that crawl at 14 seconds on <code>n = 4096</code>.</li>
    </ul>
  </div>
  <div class="ar-contrast-col ar-contrast-col--after">
    <h3>With attention-rs</h3>
    <ul>
      <li><strong>One native Rust binary</strong> with 2 core dependencies and zero Python runtime.</li>
      <li><strong>124/124 PyTorch parity (~1e-7)</strong>, explicit <code>AttentionConfig::huggingface</code>, and <code>Result</code> errors on invalid configs.</li>
      <li><strong>5 drop-in caches + vLLM COW <code>PagedKvPool</code></strong> + <code>FlexAttention</code> + FlashAttn-2 &amp; Metal SDPA ready on day one.</li>
      <li><strong>86.6× faster chunkwise causal linear scan</strong> (160.9 ms vs PyTorch’s 2,237.2 ms at <code>n = 4096</code>).</li>
    </ul>
  </div>
</div>

<div class="ar-guarantee" markdown="0">
  <div>
    <h3>Zero-Risk Engineering Guarantee</h3>
    <p>
      <strong>Zero install to evaluate</strong> (try all 3 browser labs in 10 seconds),
      <strong>zero Python to verify</strong> (<code>cargo test</code> runs 42+ core, cache, mixed-precision, and autograd tests in pure Rust), and
      <strong>zero lock-in</strong> (standard HuggingFace/lucidrains parameter names and plain <code>.safetensors</code> checkpoints).
    </p>
  </div>
  <div>
    <a class="ar-cta ar-cta--primary" href="studio/">Start Building Free →</a>
  </div>
</div>

!!! note "Parity notes & reproducible benchmarks"

    Every deliberate difference from upstream PyTorch (bugs fixed vs. bugs preserved for checkpoint
    compatibility) is documented in [Differences from PyTorch](deviations.md). Full Rust vs.
    PyTorch timings — covering chunkwise causal linear wins, small-`n` GPU dispatch, and dense
    eager `f32` baselines — are published in [Benchmarks](benchmarks.md).

## Copy-paste production recipe (5 minutes to first cached decode)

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
