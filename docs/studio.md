---
hide:
  - navigation
  - toc
---

# AutoTransformer Studio (Drag-and-Drop AutoML)

**Design any attention architecture by dragging blocks, auto-select the best attention for your
modality & hardware, and export a one-click Google Colab notebook, standardized ATDS v1 data
pipeline, and pure-Rust train/fine-tune/deploy project.**

<div id="auto-studio">
  <noscript>
    <p>Enable JavaScript to launch the interactive AutoTransformer Studio.</p>
  </noscript>
</div>

!!! tip "100% offline-capable & backed by real compiled Rust code"

    Every `spec.json` exported from this Studio compiles and runs natively via
    `attention_rs::auto::AutoTransformer` (`examples/auto_transformer.rs`). You can also open
    `docs/assets/auto-studio/offline.html` locally in any browser with zero internet connection.

## Standardized Data Format: ATDS v1

Anyone can train, test, or fine-tune a Rust Transformer on Google Colab or their own cluster by
writing a single standardized **AutoTransformer Data Standard (`ATDS v1`)** directory:

```text
my_dataset/
  manifest.json        # schema ("atds-v1"), modality, task, vocab_size / num_classes, split names
  train.safetensors    # contiguous tensors saved via safetensors (Python or Rust)
  val.safetensors      # optional validation split
  test.safetensors     # optional test split
```

| Modality | Required input tensor(s) | Target tensor | Built-in Python template |
|---|---|---|---|
| **Text** | `input_ids`: `(N, seq)` `U32` | `targets`: `(N, seq)` `U32` (LM) or `labels`: `(N,)` `U32` | `python/auto_transformer/prepare_data.py text` |
| **Image** | `pixels`: `(N, C, H, W)` `F32` | `labels`: `(N,)` `U32` | `python/auto_transformer/prepare_data.py image` |
| **Audio** | `spectrograms`: `(N, n_mels, frames)` `F32` | `labels`: `(N,)` `U32` | `python/auto_transformer/prepare_data.py audio` |
| **Video** | `frames`: `(N, T, C, H, W)` `F32` | `labels`: `(N,)` `U32` | `python/auto_transformer/prepare_data.py video` |
| **Multimodal** | `stream_a`: `(N, S_a, D_a)` + `stream_b`: `(N, S_b, D_b)` `F32` | `labels`: `(N,)` `U32` | `python/auto_transformer/prepare_data.py multimodal` |

## One-command local or Colab CLI workflow

```sh
# 1. Export any preset (or use the spec.json downloaded from the Studio above)
cargo run --release --example auto_transformer -- init --preset amazon-ergo --out work/spec.json

# 2. Standardize your data into ATDS v1 (or generate a synthetic dataset in Rust)
python3 python/auto_transformer/prepare_data.py text --input corpus.txt --out work/data

# 3. Train & save self-describing checkpoint (spec + weights in one .safetensors file)
cargo run --release --example auto_transformer -- train --spec work/spec.json --data work/data --epochs 10 --out work/model.safetensors

# 4. Evaluate on test split & fine-tune with frozen early layers
cargo run --release --example auto_transformer -- eval --checkpoint work/model.safetensors --data work/data --split test
cargo run --release --example auto_transformer -- finetune --checkpoint work/model.safetensors --data work/data --freeze-blocks 1 --epochs 4 --out work/model_ft.safetensors

# 5. Deploy & run inference directly from the single .safetensors file
cargo run --release --example auto_transformer -- infer --checkpoint work/model_ft.safetensors --prompt 65,116,116,101 --steps 16
```

Want to deploy an **existing pretrained PyTorch or HuggingFace model** in Rust instead? See
[From PyTorch to Rust](bridge.md) (`MmapBundle`) and [Production serving & kernels](serving.md)
(`AttentionConfig::huggingface`, `KvCache`, `PagedKvPool`, `MlaCache`).
