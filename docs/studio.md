---
hide:
  - navigation
  - toc
---

<div class="ar-page-banner" markdown="0">
  <div>
    <div class="ar-eyebrow">Idea → Trained .safetensors in One Afternoon · Zero Boilerplate · Free Google Colab</div>
    <h1>AutoTransformer Studio</h1>
    <p>Skip weeks of PyTorch boilerplate and dataset glue code. Pick a proven blueprint (Amazon Ergo, DeepSeek MLA, Llama 3, Qwen3-Next, ViT, Audio AST, Video, or MMDiT), drag blocks to customize, and download a 1-click Google Colab notebook that trains, fine-tunes, and exports a single native Rust-deployable <code>.safetensors</code> file.</p>
  </div>
</div>

<div id="auto-studio">
  <noscript>
    <p>Enable JavaScript to launch the interactive AutoTransformer Studio.</p>
  </noscript>
</div>

## Standardized Data Format: ATDS v1

Every dataset prepared with our Python template (`python/auto_transformer/prepare_data.py`) writes
one clean, pickle-free directory (`manifest.json` + `train/val/test.safetensors`) that loads
directly in Rust on Colab, macOS Metal, Linux CUDA, or CPU:

| Modality | Input tensor(s) | Target tensor | One-line prep command |
|---|---|---|---|
| **Text** | `input_ids`: `(N, seq)` `U32` | `targets`: `(N, seq)` `U32` | `python3 python/auto_transformer/prepare_data.py text --input corpus.txt --out work/data` |
| **Image** | `pixels`: `(N, C, H, W)` `F32` | `labels`: `(N,)` `U32` | `python3 python/auto_transformer/prepare_data.py image --input ./images/ --out work/data` |
| **Audio** | `spectrograms`: `(N, mels, frames)` `F32` | `labels`: `(N,)` `U32` | `python3 python/auto_transformer/prepare_data.py audio --input ./wavs/ --out work/data` |
| **Video** | `frames`: `(N, T, C, H, W)` `F32` | `labels`: `(N,)` `U32` | `python3 python/auto_transformer/prepare_data.py video --synthetic --out work/data` |
| **Multimodal** | `stream_a` + `stream_b` `F32` | `labels`: `(N,)` `U32` | `python3 python/auto_transformer/prepare_data.py multimodal --input pairs.npz --out work/data` |

Want to deploy an **existing pretrained PyTorch or HuggingFace model** in Rust instead? See
[From PyTorch to Rust](bridge.md) (`MmapBundle`) and [Production serving & kernels](serving.md).
