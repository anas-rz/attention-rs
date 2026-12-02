---
hide:
  - navigation
  - toc
---

# Real-world model attention atlas

**What attention mechanisms do real frontier models actually ship with?**

Explore **28 open-weight and published foundation models** — from **Amazon Ergo (1.1T MoE, 3:1
SWA + Global NoPE)**, **DeepSeek-V3/R1 (MLA)**, **Llama 3.1 / Llama 4**, **Qwen3 / Qwen3-Next**,
**Gemma 2 / 3**, and **OpenAI gpt-oss** to **FLUX.1 / SD3**, **SegFormer**, **TimeSformer**, and
**AlphaFold2** — complete with:

- **⚡ Live KV-Cache Simulator:** slide context length from `4K` to `1M` and toggle `BF16` / `INT8`
  / `FP32` to see exactly why modern models moved from MHA → GQA → Sliding Windows → MLA & Hybrid
  DeltaNet;
- **📋 One-click `attention-rs` Rust recipes:** click any model card to copy the exact Rust
  configuration that reproduces its attention layer;
- **⚖️ Side-by-side comparison & KV Leaderboard:** pit any two models against each other (try
  *Llama 3.1 70B vs. DeepSeek-V3*) or jump straight into the
  [Attention explorer](visualizer.md) to visualize its exact mechanism interactively.

!!! tip "100% offline-capable & based on verified public specs"

    All specs come from official technical reports and released `config.json` files. Open-weight
    models are badged **Open Weights**; architecture-only papers are badged **Paper**. After
    cloning, you can also open `docs/assets/model-atlas/offline.html` directly in your browser with
    no server or internet connection.

<div id="model-atlas">
  <noscript>
    <p>Enable JavaScript to use the interactive Real-World Model Attention Atlas.</p>
  </noscript>
</div>

## The five eras of production attention

| Era | Signature mechanism | Representative models | What bottleneck it solved |
|---|---|---|---|
| **2017–2022** | Classic MHA + Absolute / T5 / ALiBi | GPT-2/3, T5, BLOOM, MPT | Expressivity & early length extrapolation |
| **2023** | MQA / GQA + Rolling Sliding Window | StarCoder, Mistral 7B, Mixtral | Slashed decode KV-cache bandwidth `4×–48×` |
| **2024** | High-Base / YaRN / Llama-3 RoPE + QK-Norm / Softcap + MLA | Llama 3.1, Qwen2.5, Gemma 2, DeepSeek-V2/V3, Diff Transformer | Stable 128K training & `~57×` KV compression via latent projection |
| **2025–2026** | Hybrid SWA + Global NoPE, Hybrid DeltaNet, Learned Sinks, Native Sparse | Amazon Ergo 1.1T, Qwen3-Next, Kimi Linear, Gemma 3, gpt-oss, Llama 4, DeepSeek NSA | Sub-quadratic / 1M–10M long contexts with tiny KV caches |
| **Multimodal & Science** | MMDiT 2D RoPE, Spatial Reduction, Space-Time, Evoformer + 3D IPA | FLUX.1, SD3, SegFormer, TimeSformer, Perceiver IO, AlphaFold2 | Joint image+text, video, raw byte arrays, and 3D SE(3) geometry |
