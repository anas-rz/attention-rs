---
hide:
  - navigation
  - toc
---

<div class="ar-page-banner" markdown="0">
  <div>
    <div class="ar-eyebrow">28 Real-World Models · Verified Public Specs · Live 4K–1M KV Calculator</div>
    <h1>Real-World Model Attention Atlas</h1>
    <p>See what Amazon Ergo 1.1T, DeepSeek-V3/R1, Llama 3.1/4, Qwen3-Next, Gemma 3, gpt-oss, FLUX.1, and AlphaFold2 actually ship with — simulate their KV cache live and copy their exact <code>attention-rs</code> Rust config.</p>
  </div>
  <div>
    <a class="ar-cta ar-cta--primary" href="../studio/">🧩 Build Your Own in Studio →</a>
  </div>
</div>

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
