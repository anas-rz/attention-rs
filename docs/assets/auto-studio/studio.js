/* AutoTransformer Drag-and-Drop Studio — 100% client-side, zero dependencies.
 * Builds valid `attention-rs` ModelSpec JSON, Google Colab .ipynb notebooks,
 * ATDS v1 Python data-prep scripts, and Rust train/finetune/deploy code. */

(function () {
  "use strict";

  const COLAB_TEMPLATE_URL =
    "https://colab.research.google.com/github/anas-rz/attention-rs/blob/main/notebooks/auto_transformer_colab.ipynb";

  const PALETTE_BLOCKS = [
    { kind: "mha", title: "MHA / GQA / MQA", sub: "RoPE · QK-Norm · Softcap · Sinks" },
    { kind: "mla", title: "DeepSeek MLA", sub: "Compressed c_kv + MlaCache" },
    { kind: "local_swa", title: "Local Sliding Window", sub: "Capped O(W) KV ring buffer" },
    { kind: "diff_attn", title: "Differential Attention", sub: "Dual-softmax noise cancellation" },
    { kind: "gated_delta", title: "Gated DeltaNet / GLA", sub: "O(d²) constant recurrent state" },
    { kind: "linear", title: "Chunkwise Linear Attn", sub: "O(n·d²) parallel scan (14× CPU)" },
    { kind: "performer", title: "Performer (FAVOR+)", sub: "Orthogonal random kernel features" },
    { kind: "mmdit", title: "MMDiT Dual-Stream", sub: "Joint text + image/audio attention" },
  ];

  function mkBlock(overrides) {
    return Object.assign(
      {
        attn: "mha",
        heads: 4,
        kv_heads: 2,
        dim_head: 16,
        causal: true,
        rotary: true,
        rotary_theta: 10000,
        qk_norm: false,
        logit_softclamp: null,
        head_learned_sink: false,
        window_size: 8,
        latent_kv: 24,
        latent_q: 32,
        norm: "rms_norm",
        ffn: "swiglu",
        ffn_mult: 3,
        moe_experts: 4,
        moe_top_k: 2,
      },
      overrides || {},
    );
  }

  const PRESETS = [
    {
      id: "amazon-ergo",
      label: "Amazon Ergo (1.1T style)",
      sub: "Text · 3:1 SWA+RoPE / Global NoPE · SqReLU MoE",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "amazon-ergo-auto",
        modality: "text",
        task: "causal_lm",
        dim: 64,
        vocab_size: 256,
        num_classes: 0,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 1024,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "local_swa", window_size: 8, rotary_theta: 1000000, qk_norm: true, ffn: "squared_relu" }),
          mkBlock({ attn: "local_swa", window_size: 8, rotary_theta: 1000000, qk_norm: true, ffn: "moe" }),
          mkBlock({ attn: "local_swa", window_size: 8, rotary_theta: 1000000, qk_norm: true, ffn: "moe" }),
          mkBlock({ attn: "mha", kv_heads: 2, rotary: false, qk_norm: true, ffn: "moe" }),
        ],
      }),
    },
    {
      id: "llama3",
      label: "Llama 3.1 Decoder",
      sub: "Text · Contiguous GQA · RoPE θ=500K · SwiGLU",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "llama3-auto",
        modality: "text",
        task: "causal_lm",
        dim: 64,
        vocab_size: 256,
        num_classes: 0,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 512,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "mha", kv_heads: 2, rotary_theta: 500000 }),
          mkBlock({ attn: "mha", kv_heads: 2, rotary_theta: 500000 }),
          mkBlock({ attn: "mha", kv_heads: 2, rotary_theta: 500000 }),
          mkBlock({ attn: "mha", kv_heads: 2, rotary_theta: 500000 }),
        ],
      }),
    },
    {
      id: "deepseek-mla",
      label: "DeepSeek-V3 MLA",
      sub: "Text · Latent KV compression + MoE",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "deepseek-mla-auto",
        modality: "text",
        task: "causal_lm",
        dim: 64,
        vocab_size: 256,
        num_classes: 0,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 512,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "mla", latent_q: 32, latent_kv: 24, ffn: "moe" }),
          mkBlock({ attn: "mla", latent_q: 32, latent_kv: 24, ffn: "moe" }),
          mkBlock({ attn: "mla", latent_q: 32, latent_kv: 24, ffn: "moe" }),
          mkBlock({ attn: "mla", latent_q: 32, latent_kv: 24, ffn: "moe" }),
        ],
      }),
    },
    {
      id: "qwen3-next",
      label: "Qwen3-Next Hybrid",
      sub: "Text · 3:1 Gated DeltaNet + Full GQA",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "qwen3-next-auto",
        modality: "text",
        task: "causal_lm",
        dim: 64,
        vocab_size: 256,
        num_classes: 0,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 1024,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "gated_delta" }),
          mkBlock({ attn: "gated_delta" }),
          mkBlock({ attn: "gated_delta" }),
          mkBlock({ attn: "mha", kv_heads: 2, qk_norm: true }),
        ],
      }),
    },
    {
      id: "diff-transformer",
      label: "Diff Transformer",
      sub: "Text · Noise-cancelling dual-softmax",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "diff-transformer-auto",
        modality: "text",
        task: "causal_lm",
        dim: 64,
        vocab_size: 256,
        num_classes: 0,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 512,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "diff_attn", dim_head: 8, kv_heads: 2 }),
          mkBlock({ attn: "diff_attn", dim_head: 8, kv_heads: 2 }),
          mkBlock({ attn: "diff_attn", dim_head: 8, kv_heads: 2 }),
        ],
      }),
    },
    {
      id: "vit",
      label: "Vision Transformer (ViT)",
      sub: "Image · Patchify Conv2d + QK-Norm MHA",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "vit-auto",
        modality: "image",
        task: "classification",
        dim: 64,
        vocab_size: 0,
        num_classes: 4,
        in_channels: 3,
        patch_size: 4,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 256,
        final_norm: "layer_norm",
        blocks: [
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true, norm: "layer_norm", ffn: "gelu" }),
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true, norm: "layer_norm", ffn: "gelu" }),
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true, norm: "layer_norm", ffn: "gelu" }),
        ],
      }),
    },
    {
      id: "audio-ast",
      label: "Audio Spectrogram (AST)",
      sub: "Audio · Mel-Patchify + Linear/MHA Hybrid",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "audio-ast-auto",
        modality: "audio",
        task: "classification",
        dim: 64,
        vocab_size: 0,
        num_classes: 4,
        in_channels: 1,
        patch_size: 4,
        n_mels: 32,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 256,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "linear", causal: false }),
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true }),
        ],
      }),
    },
    {
      id: "video-timesformer",
      label: "Video Transformer",
      sub: "Video · Tubelet Stem + Bidirectional MHA",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "video-transformer-auto",
        modality: "video",
        task: "classification",
        dim: 64,
        vocab_size: 0,
        num_classes: 4,
        in_channels: 3,
        patch_size: 4,
        n_mels: 0,
        stream_a_dim: 64,
        stream_b_dim: 64,
        max_seq_len: 512,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true }),
          mkBlock({ attn: "mha", kv_heads: 4, causal: false, qk_norm: true }),
        ],
      }),
    },
    {
      id: "mmdit",
      label: "FLUX / SD3 MMDiT",
      sub: "Multimodal · Dual-Stream Joint Attention",
      spec: () => ({
        schema: "auto-transformer-v1",
        name: "mmdit-multimodal-auto",
        modality: "multimodal",
        task: "classification",
        dim: 64,
        vocab_size: 0,
        num_classes: 4,
        in_channels: 0,
        patch_size: 0,
        n_mels: 0,
        stream_a_dim: 48,
        stream_b_dim: 64,
        max_seq_len: 256,
        final_norm: "rms_norm",
        blocks: [
          mkBlock({ attn: "mmdit", causal: false, qk_norm: true }),
          mkBlock({ attn: "mmdit", causal: false, qk_norm: true }),
        ],
      }),
    },
  ];

  function estimateParams(spec) {
    const d = spec.dim || 64;
    let total = 0;
    let active = 0;
    // Stem + Head
    if (spec.modality === "text") {
      total += (spec.vocab_size || 256) * d;
      active += (spec.vocab_size || 256) * d;
    } else if (spec.modality === "image" || spec.modality === "video") {
      const p = spec.patch_size || 4;
      const c = spec.in_channels || 3;
      total += c * p * p * d;
      active += c * p * p * d;
    } else if (spec.modality === "audio") {
      const p = spec.patch_size || 4;
      total += p * p * d;
      active += p * p * d;
    } else {
      total += ((spec.stream_a_dim || d) + (spec.stream_b_dim || d)) * d;
      active += ((spec.stream_a_dim || d) + (spec.stream_b_dim || d)) * d;
    }
    const outDim = spec.task === "causal_lm" ? spec.vocab_size || 256 : spec.num_classes || 4;
    total += d * outDim;
    active += d * outDim;

    for (const b of spec.blocks) {
      const inner = b.heads * b.dim_head;
      const kvInner = (b.kv_heads || b.heads) * b.dim_head;
      let attnP = d * (inner + 2 * kvInner) + inner * d;
      if (b.attn === "mla") {
        const lq = b.latent_q || Math.floor(d / 2);
        const lkv = b.latent_kv || Math.floor(d / 2);
        attnP = d * (lq + lkv) + lq * inner + lkv * (2 * inner) + inner * d;
      } else if (b.attn === "mmdit") {
        attnP = 2 * (d * 3 * inner + inner * d);
      }
      const h = d * (b.ffn_mult || 3);
      let ffnTotal = 2 * d * h;
      let ffnActive = ffnTotal;
      if (b.ffn === "swiglu" || b.ffn === "geglu") {
        ffnTotal = 3 * d * h;
        ffnActive = ffnTotal;
      } else if (b.ffn === "moe") {
        const eh = Math.max(d, Math.floor(h / 2));
        const E = b.moe_experts || 4;
        const k = Math.min(b.moe_top_k || 2, E);
        ffnTotal = d * E + (E + 1) * 2 * d * eh;
        ffnActive = d * E + (k + 1) * 2 * d * eh;
      }
      if (spec.modality === "multimodal" && b.attn === "mmdit") {
        ffnTotal *= 2;
        ffnActive *= 2;
      }
      total += attnP + ffnTotal + 2 * d;
      active += attnP + ffnActive + 2 * d;
    }
    return { total, active };
  }

  function fmtNum(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function fmtBytes(b) {
    if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
    return b + " B";
  }

  function estimateKv128k(spec) {
    if (spec.task !== "causal_lm") return null;
    const ctx = 131072;
    let bytes = 0;
    for (const b of spec.blocks) {
      if (b.attn === "gated_delta" || b.attn === "linear" || b.attn === "performer") {
        bytes += b.heads * b.dim_head * b.dim_head * 4;
      } else if (b.attn === "mla") {
        bytes += (b.latent_kv || Math.floor(spec.dim / 2)) * ctx * 2;
      } else if (b.attn === "local_swa") {
        bytes += 2 * (b.kv_heads || b.heads) * b.dim_head * Math.min(ctx, b.window_size || 512) * 2;
      } else {
        bytes += 2 * (b.kv_heads || b.heads) * b.dim_head * ctx * 2;
      }
    }
    return bytes;
  }

  function serializeSpec(spec) {
    // Emit clean JSON matching `attention_rs::auto::ModelSpec::from_json_str`
    const out = {
      schema: "auto-transformer-v1",
      name: spec.name,
      modality: spec.modality,
      task: spec.task,
      dim: Number(spec.dim),
      vocab_size: Number(spec.vocab_size || 0),
      num_classes: Number(spec.num_classes || 0),
      in_channels: Number(spec.in_channels || 0),
      patch_size: Number(spec.patch_size || 0),
      n_mels: Number(spec.n_mels || 0),
      stream_a_dim: Number(spec.stream_a_dim || spec.dim),
      stream_b_dim: Number(spec.stream_b_dim || spec.dim),
      max_seq_len: Number(spec.max_seq_len || 512),
      final_norm: spec.final_norm,
      blocks: spec.blocks.map((b) => {
        const obj = {
          attn: b.attn,
          heads: Number(b.heads),
          dim_head: Number(b.dim_head),
          causal: Boolean(b.causal),
          rotary: Boolean(b.rotary),
          rotary_theta: Number(b.rotary_theta || 10000),
          qk_norm: Boolean(b.qk_norm),
          norm: b.norm,
          ffn: b.ffn,
          ffn_mult: Number(b.ffn_mult || 3),
        };
        if (b.kv_heads) obj.kv_heads = Number(b.kv_heads);
        if (b.logit_softclamp) obj.logit_softclamp = Number(b.logit_softclamp);
        if (b.head_learned_sink) obj.head_learned_sink = true;
        if (b.attn === "local_swa") obj.window_size = Number(b.window_size || 8);
        if (b.attn === "mla") {
          obj.latent_kv = Number(b.latent_kv || Math.floor(spec.dim / 2));
          if (b.latent_q) obj.latent_q = Number(b.latent_q);
        }
        if (b.ffn === "moe") {
          obj.moe_experts = Number(b.moe_experts || 4);
          obj.moe_top_k = Number(b.moe_top_k || 2);
        }
        return obj;
      }),
    };
    return JSON.stringify(out, null, 2);
  }

  function generateRustCode(spec) {
    const specStr = serializeSpec(spec).replace(/\\/g, "\\\\");
    const deploySnippet =
      spec.task === "causal_lm"
        ? `let tokens = deployed.generate_greedy(&[65, 116, 116, 101], 16, &dev)?;
    println!("Deployed generation: {:?}", tokens);`
        : `let sample = test_split.gather_batch(&[0, 1], &dev)?;
    let preds = deployed.predict_classes(&sample)?;
    println!("Deployed predictions: {:?}", preds);`;

    return `// Cargo.toml:
// attention-rs = { git = "https://github.com/anas-rz/attention-rs" } # add features = ["cuda"] or ["metal"]
// candle-core = "0.11.1"
// candle-nn = "0.11.1"

use attention_rs::auto::{
    AutoTransformer, ModelSpec, TrainConfig, evaluate_model, load_checkpoint,
    save_checkpoint, train_model,
};
use attention_rs::dataset::DatasetSplit;
use candle_core::{DType, Device, Result};
use candle_nn::{VarBuilder, VarMap};

const SPEC_JSON: &str = r#"${specStr}"#;

fn main() -> Result<()> {
    let dev = Device::Cpu; // or Device::new_cuda(0)? / Device::new_metal(0)?
    let spec = ModelSpec::from_json_str(SPEC_JSON)?;

    // 1. Load standardized ATDS v1 dataset (prepared by python/auto_transformer/prepare_data.py)
    let (_manifest, train_split) = DatasetSplit::load_from_dir("work/data", "train", &Device::Cpu)?;
    let (_, test_split) = DatasetSplit::load_from_dir("work/data", "test", &Device::Cpu)?;

    // 2. Build & train your drag-and-drop Transformer
    let varmap = VarMap::new();
    let model = AutoTransformer::from_spec(spec.clone(), VarBuilder::from_varmap(&varmap, DType::F32, &dev))?;
    let report = train_model(&model, &varmap, &train_split, &TrainConfig {
        epochs: 10,
        batch_size: 16,
        lr: 3e-3,
        ..Default::default()
    }, &dev)?;
    println!("Trained {} params: loss {:.4} -> {:.4}",
        report.trainable_params, report.epoch_losses[0], report.epoch_losses.last().unwrap());

    // 3. Evaluate & save self-describing .safetensors checkpoint (spec + weights in one file)
    let metrics = evaluate_model(&model, &test_split, 16, &dev)?;
    println!("Test loss: {:.4}, accuracy: {:?}", metrics.loss, metrics.accuracy);
    save_checkpoint("work/${spec.name}.safetensors", &spec, &varmap)?;

    // 4. Fine-tune later (freeze stem + block 0) & deploy as a single native Rust binary
    let (deployed, ft_vm) = load_checkpoint("work/${spec.name}.safetensors", DType::F32, &dev)?;
    let _ft = train_model(&deployed, &ft_vm, &train_split, &TrainConfig {
        epochs: 3,
        batch_size: 16,
        lr: 1e-3,
        freeze_prefixes: vec!["stem.".into(), "blocks.0.".into()],
        ..Default::default()
    }, &dev)?;
    save_checkpoint("work/${spec.name}_ft.safetensors", &deployed.spec, &ft_vm)?;

    ${deploySnippet}
    Ok(())
}`;
  }

  function generateDataPrepCode(spec) {
    const mod = spec.modality;
    if (mod === "text") {
      return `# ATDS v1 Data Prep Template — Text (Causal LM)
# Run directly in Google Colab or locally:
#   pip install safetensors numpy
#   python prepare_data.py text --input your_corpus.txt --seq-len 64 --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

raw = Path("your_corpus.txt").read_bytes() if Path("your_corpus.txt").exists() else (
    b"Replace with any UTF-8 text, code repo, or tokenized dataset. " * 400
)
ids = np.frombuffer(raw, dtype=np.uint8).astype(np.uint32)
seq = 64
n = (len(ids) - 1) // seq
x = np.stack([ids[i * seq : i * seq + seq] for i in range(n)])
y = np.stack([ids[i * seq + 1 : i * seq + 1 + seq] for i in range(n)])

out = Path("work/data"); out.mkdir(parents=True, exist_ok=True)
split = max(1, int(n * 0.9))
save_file({"input_ids": np.ascontiguousarray(x[:split]), "targets": np.ascontiguousarray(y[:split])},
          str(out / "train.safetensors"), metadata={"schema": "atds-v1", "modality": "text"})
save_file({"input_ids": np.ascontiguousarray(x[split:]), "targets": np.ascontiguousarray(y[split:])},
          str(out / "test.safetensors"), metadata={"schema": "atds-v1", "modality": "text"})
(out / "manifest.json").write_text(json.dumps({
    "schema": "atds-v1", "name": "${spec.name}-data", "modality": "text", "task": "${spec.task}",
    "vocab_size": ${spec.vocab_size || 256}, "splits": {"train": "train.safetensors", "test": "test.safetensors"}
}, indent=2))`;
    }
    if (mod === "image") {
      return `# ATDS v1 Data Prep Template — Image Classification (pixels: [N, C, H, W] F32 + labels: [N] U32)
# CLI shortcut: python python/auto_transformer/prepare_data.py image --input ./images_by_class/ --size 32 --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

# Replace with PIL image loading from your folders (shape: [N, ${spec.in_channels || 3}, H, W]):
n, c, sz, k = 128, ${spec.in_channels || 3}, 16, ${spec.num_classes || 4}
labels = (np.arange(n) % k).astype(np.uint32)
pixels = np.random.default_rng(42).normal(0, 0.25, (n, c, sz, sz)).astype(np.float32)
for i in range(n): pixels[i] += (labels[i] - k / 2.0) * 0.6

out = Path("work/data"); out.mkdir(parents=True, exist_ok=True)
split = int(n * 0.85)
save_file({"pixels": pixels[:split], "labels": labels[:split]}, str(out / "train.safetensors"), metadata={"schema": "atds-v1", "modality": "image"})
save_file({"pixels": pixels[split:], "labels": labels[split:]}, str(out / "test.safetensors"), metadata={"schema": "atds-v1", "modality": "image"})
(out / "manifest.json").write_text(json.dumps({
    "schema": "atds-v1", "name": "${spec.name}-data", "modality": "image", "task": "classification",
    "num_classes": k, "splits": {"train": "train.safetensors", "test": "test.safetensors"}
}, indent=2))`;
    }
    if (mod === "audio") {
      return `# ATDS v1 Data Prep Template — Audio Spectrograms (spectrograms: [N, n_mels, frames] F32 + labels: [N] U32)
# CLI shortcut: python python/auto_transformer/prepare_data.py audio --input ./wavs_by_class/ --n-mels ${spec.n_mels || 32} --frames 32 --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

n, mels, frames, k = 128, ${spec.n_mels || 32}, 16, ${spec.num_classes || 4}
labels = (np.arange(n) % k).astype(np.uint32)
specs = np.random.default_rng(42).normal(-0.2, 0.15, (n, mels, frames)).astype(np.float32)
for i in range(n):
    band = int(labels[i] * mels // k)
    specs[i, max(0, band - 2):min(mels, band + 3), :] += 1.4

out = Path("work/data"); out.mkdir(parents=True, exist_ok=True)
split = int(n * 0.85)
save_file({"spectrograms": specs[:split], "labels": labels[:split]}, str(out / "train.safetensors"), metadata={"schema": "atds-v1", "modality": "audio"})
save_file({"spectrograms": specs[split:], "labels": labels[split:]}, str(out / "test.safetensors"), metadata={"schema": "atds-v1", "modality": "audio"})
(out / "manifest.json").write_text(json.dumps({
    "schema": "atds-v1", "name": "${spec.name}-data", "modality": "audio", "task": "classification",
    "num_classes": k, "splits": {"train": "train.safetensors", "test": "test.safetensors"}
}, indent=2))`;
    }
    if (mod === "video") {
      return `# ATDS v1 Data Prep Template — Video Clips (frames: [N, T, C, H, W] F32 + labels: [N] U32)
# CLI shortcut: python python/auto_transformer/prepare_data.py video --synthetic --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

n, t, c, sz, k = 64, 4, ${spec.in_channels || 3}, 8, ${spec.num_classes || 4}
labels = (np.arange(n) % k).astype(np.uint32)
frames = np.random.default_rng(42).normal(0, 0.2, (n, t, c, sz, sz)).astype(np.float32)
for i in range(n):
    sign = 1.0 if labels[i] % 2 == 0 else -1.0
    for f in range(t): frames[i, f] += sign * ((f + 1) / t) + labels[i] * 0.3

out = Path("work/data"); out.mkdir(parents=True, exist_ok=True)
split = int(n * 0.8)
save_file({"frames": frames[:split], "labels": labels[:split]}, str(out / "train.safetensors"), metadata={"schema": "atds-v1", "modality": "video"})
save_file({"frames": frames[split:], "labels": labels[split:]}, str(out / "test.safetensors"), metadata={"schema": "atds-v1", "modality": "video"})
(out / "manifest.json").write_text(json.dumps({
    "schema": "atds-v1", "name": "${spec.name}-data", "modality": "video", "task": "classification",
    "num_classes": k, "splits": {"train": "train.safetensors", "test": "test.safetensors"}
}, indent=2))`;
    }
    return `# ATDS v1 Data Prep Template — Multimodal Dual-Stream (stream_a + stream_b + labels)
# CLI shortcut: python python/auto_transformer/prepare_data.py multimodal --input pairs.npz --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

n, k = 128, ${spec.num_classes || 4}
labels = (np.arange(n) % k).astype(np.uint32)
rng = np.random.default_rng(42)
stream_a = rng.normal(0, 0.2, (n, 8, ${spec.stream_a_dim || 48})).astype(np.float32)
stream_b = rng.normal(0, 0.2, (n, 12, ${spec.stream_b_dim || 64})).astype(np.float32)
for i in range(n):
    bias = float(labels[i]) - k / 2.0
    stream_a[i] += bias * 0.7
    stream_b[i] -= bias * 0.5

out = Path("work/data"); out.mkdir(parents=True, exist_ok=True)
split = int(n * 0.85)
save_file({"stream_a": stream_a[:split], "stream_b": stream_b[:split], "labels": labels[:split]}, str(out / "train.safetensors"), metadata={"schema": "atds-v1", "modality": "multimodal"})
save_file({"stream_a": stream_a[split:], "stream_b": stream_b[split:], "labels": labels[split:]}, str(out / "test.safetensors"), metadata={"schema": "atds-v1", "modality": "multimodal"})
(out / "manifest.json").write_text(json.dumps({
    "schema": "atds-v1", "name": "${spec.name}-data", "modality": "multimodal", "task": "classification",
    "num_classes": k, "splits": {"train": "train.safetensors", "test": "test.safetensors"}
}, indent=2))`;
  }

  function generateColabNotebook(spec) {
    const specJson = serializeSpec(spec);
    const dataScript = generateDataPrepCode(spec);
    const cell = (type, lines) =>
      type === "markdown"
        ? { cell_type: "markdown", metadata: {}, source: lines }
        : { cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: lines };

    const nb = {
      nbformat: 4,
      nbformat_minor: 4,
      metadata: {
        colab: { name: `${spec.name}_colab.ipynb`, provenance: [] },
        kernelspec: { display_name: "Python 3", name: "python3" },
      },
      cells: [
        cell("markdown", [
          `# ${spec.name} — AutoTransformer Google Colab Pipeline\n`,
          "\n",
          `Generated directly from **attention-rs AutoTransformer Studio** (\`modality = ${spec.modality}\`, \`task = ${spec.task}\`, \`${spec.blocks.length}\` blocks).\n`,
          "Runs end-to-end: **Rust setup → ATDS v1 data prep → Train → Test → Selective Fine-Tune → Save `.safetensors` → Deploy Inference**.",
        ]),
        cell("code", [
          "#@title 1. Install Rust & clone attention-rs\n",
          "import os, shutil\n",
          "if not shutil.which('cargo'):\n",
          "    !curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y\n",
          "os.environ['PATH'] = os.path.expanduser('~/.cargo/bin') + ':' + os.environ['PATH']\n",
          "if not os.path.exists('attention-rs'):\n",
          "    !git clone --depth 1 https://github.com/anas-rz/attention-rs.git\n",
          "%cd attention-rs\n",
          "!pip -q install safetensors numpy pillow\n",
        ]),
        cell("code", [
          "#@title 2. Write your exact drag-and-drop ModelSpec (work/spec.json)\n",
          "from pathlib import Path\n",
          "Path('work').mkdir(exist_ok=True)\n",
          `SPEC = r'''${specJson}'''\n`,
          "Path('work/spec.json').write_text(SPEC)\n",
          "print('Wrote work/spec.json')\n",
        ]),
        cell("code", [
          `#@title 3. Prepare standardized ATDS v1 dataset (${spec.modality})\n`,
          ...dataScript.split("\n").map((l) => l + "\n"),
        ]),
        cell("code", [
          "#@title 4. Train, Evaluate, Fine-Tune & Save Weights (.safetensors)\n",
          "EPOCHS = 10 #@param {type:'integer'}\n",
          "USE_CUDA = False #@param {type:'boolean'}\n",
          "feat = '--features cuda' if USE_CUDA else ''\n",
          "dev = '--cuda' if USE_CUDA else ''\n",
          "!cargo run --release {feat} --example auto_transformer -- train --spec work/spec.json --data work/data --epochs {EPOCHS} {dev} --out work/model.safetensors\n",
          "!cargo run --release {feat} --example auto_transformer -- eval --checkpoint work/model.safetensors --data work/data --split test {dev}\n",
          "!cargo run --release {feat} --example auto_transformer -- finetune --checkpoint work/model.safetensors --data work/data --freeze-blocks 1 --epochs 4 {dev} --out work/model_ft.safetensors\n",
        ]),
        cell("code", [
          "#@title 5. Run Rust Deployment Inference & Download Checkpoint\n",
          "!cargo run --release --example auto_transformer -- infer --checkpoint work/model_ft.safetensors --data work/data --prompt 65,116,116,101 --steps 12\n",
          "try:\n",
          "    from google.colab import files\n",
          "    files.download('work/model_ft.safetensors')\n",
          "except ImportError:\n",
          "    print('Checkpoint saved at work/model_ft.safetensors')\n",
        ]),
      ],
    };
    return JSON.stringify(nb, null, 2);
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime || "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function copyText(text, btn) {
    const orig = btn.textContent;
    const ok = () => {
      btn.textContent = "✓ Copied!";
      setTimeout(() => (btn.textContent = orig), 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(ok).catch(() => fallbackCopy(text, ok));
    } else fallbackCopy(text, ok);
  }

  function fallbackCopy(text, ok) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      ok();
    } catch (_) {}
    document.body.removeChild(ta);
  }

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null || v === false) continue;
        if (k === "class") el.className = v;
        else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
        else el.setAttribute(k, v === true ? "" : String(v));
      }
    }
    const add = (c) => {
      if (c == null || c === false) return;
      if (Array.isArray(c)) c.forEach(add);
      else if (c instanceof Node) el.appendChild(c);
      else el.appendChild(document.createTextNode(String(c)));
    };
    add(children);
    return el;
  }

  class AutoStudio {
    constructor(root) {
      this.root = root;
      this.spec = PRESETS[0].spec();
      this.selectedBlock = 0;
      this.exportTab = "colab"; // "colab" | "rust" | "data" | "json"
      this.advisor = { modality: "text", goal: "long_ctx", hw: "colab_t4" };
      this.advisorNote =
        "Loaded Amazon Ergo 3:1 Hybrid SWA + Global NoPE preset: caps 75% of layers to a fixed sliding window while keeping 1M-token global recall.";
      this.dragPayload = null;
      this.render();
    }

    runAdvisor() {
      const { modality, goal, hw } = this.advisor;
      let presetId = "llama3";
      let note = "";
      if (modality === "image") {
        presetId = "vit";
        note = "AutoML selected ViT (Patchify + QK-Norm bidirectional MHA) for spatial image classification.";
      } else if (modality === "audio") {
        presetId = "audio-ast";
        note = "AutoML selected Audio Spectrogram Transformer (Mel-Patchify + Linear/MHA hybrid) for long time-frequency frames.";
      } else if (modality === "video") {
        presetId = "video-timesformer";
        note = "AutoML selected Video Transformer (Tubelet stem + QK-Norm attention) for spatio-temporal clips.";
      } else if (modality === "multimodal") {
        presetId = "mmdit";
        note = "AutoML selected FLUX/SD3 MMDiT (Dual-Stream joint attention with per-stream QK-Norm) for heterogeneous multimodal inputs.";
      } else {
        if (goal === "long_ctx") {
          presetId = hw === "colab_a100" ? "deepseek-mla" : "amazon-ergo";
          note =
            presetId === "deepseek-mla"
              ? "AutoML selected DeepSeek-V3 MLA + MoE: ~57× smaller KV cache with zero-decompression MlaCache on A100."
              : "AutoML selected Amazon Ergo 3:1 Hybrid SWA + Global NoPE: cuts 75% of KV memory for T4 / edge GPUs while keeping 1M-token recall.";
        } else if (goal === "low_ram") {
          presetId = "qwen3-next";
          note = "AutoML selected Qwen3-Next 3:1 Gated DeltaNet + Full GQA: constant O(d²) recurrent state on 75% of layers for tiny RAM & fast CPU/edge decode.";
        } else if (goal === "retrieval") {
          presetId = "diff-transformer";
          note = "AutoML selected Microsoft Diff Transformer: dual-softmax subtraction cancels common-mode attention noise for cleaner needle-in-a-haystack recall.";
        } else {
          presetId = "llama3";
          note = "AutoML selected Llama 3.1 Contiguous GQA + RoPE + SwiGLU: balanced quality, FlashAttention-2/Metal SDPA compatibility, and simple KV caching.";
        }
      }
      const p = PRESETS.find((x) => x.id === presetId) || PRESETS[0];
      this.spec = p.spec();
      // Scale default model width cleanly based on hardware budget
      if (hw === "colab_a100") {
        this.spec.dim = 256;
        this.spec.blocks.forEach((b) => {
          b.heads = 8;
          b.kv_heads = b.kv_heads ? Math.min(2, b.heads) : 8;
          b.dim_head = b.attn === "diff_attn" ? 16 : 32;
          if (b.attn === "mla") {
            b.latent_q = 128;
            b.latent_kv = 64;
          }
        });
      } else if (hw === "colab_t4") {
        this.spec.dim = 128;
        this.spec.blocks.forEach((b) => {
          b.heads = 4;
          b.kv_heads = b.kv_heads ? Math.min(2, b.heads) : 4;
          b.dim_head = b.attn === "diff_attn" ? 16 : 32;
          if (b.attn === "mla") {
            b.latent_q = 64;
            b.latent_kv = 32;
          }
        });
      }
      this.selectedBlock = 0;
      this.advisorNote = note + ` (Sized to d=${this.spec.dim} for ${hw.replace("_", " ").toUpperCase()}; tune any block below!)`;
      this.render();
    }

    addBlock(kind, insertIdx) {
      const d = this.spec.dim || 64;
      const heads = Math.max(2, Math.min(8, Math.floor(d / 16)));
      const dh = kind === "diff_attn" ? Math.max(8, Math.floor(d / (heads * 2))) : Math.max(8, Math.floor(d / heads));
      const causal = this.spec.task === "causal_lm";
      const blk = mkBlock({
        attn: kind,
        heads,
        kv_heads: kind === "mha" || kind === "diff_attn" ? Math.max(1, Math.floor(heads / 2)) : heads,
        dim_head: dh,
        causal,
        qk_norm: kind === "mmdit" || kind === "local_swa",
        latent_q: Math.floor(d / 2),
        latent_kv: Math.max(16, Math.floor(d / 3)),
      });
      if (typeof insertIdx === "number" && insertIdx >= 0 && insertIdx <= this.spec.blocks.length) {
        this.spec.blocks.splice(insertIdx, 0, blk);
        this.selectedBlock = insertIdx;
      } else {
        this.spec.blocks.push(blk);
        this.selectedBlock = this.spec.blocks.length - 1;
      }
      this.render();
    }

    moveBlock(from, to) {
      if (from === to || from < 0 || to < 0 || from >= this.spec.blocks.length || to >= this.spec.blocks.length) return;
      const [item] = this.spec.blocks.splice(from, 1);
      this.spec.blocks.splice(to, 0, item);
      this.selectedBlock = to;
      this.render();
    }

    render() {
      this.root.innerHTML = "";
      this.root.classList.add("as");

      const { total, active } = estimateParams(this.spec);
      const trainBytes = total * 16; // F32 weights + grads + AdamW m/v
      const kv128k = estimateKv128k(this.spec);

      // 1. AutoML Advisor bar
      const modSel = h(
        "select",
        {
          class: "as-select",
          onchange: (e) => (this.advisor.modality = e.target.value),
        },
        [
          ["text", "Modality: Text"],
          ["image", "Modality: Image"],
          ["audio", "Modality: Audio"],
          ["video", "Modality: Video"],
          ["multimodal", "Modality: Multimodal"],
        ].map(([v, l]) => h("option", { value: v, selected: this.advisor.modality === v }, l)),
      );
      const goalSel = h(
        "select",
        {
          class: "as-select",
          onchange: (e) => (this.advisor.goal = e.target.value),
        },
        [
          ["long_ctx", "Goal: Long Context (128K–1M)"],
          ["balanced", "Goal: Balanced General LM"],
          ["low_ram", "Goal: Constant-RAM / Edge CPU"],
          ["retrieval", "Goal: Noise-Free Retrieval"],
        ].map(([v, l]) => h("option", { value: v, selected: this.advisor.goal === v }, l)),
      );
      const hwSel = h(
        "select",
        {
          class: "as-select",
          onchange: (e) => (this.advisor.hw = e.target.value),
        },
        [
          ["cpu_edge", "Target: Fast CPU / Smoke Test"],
          ["colab_t4", "Target: Free Google Colab T4 (16GB)"],
          ["colab_a100", "Target: Google Colab A100 (40GB)"],
        ].map(([v, l]) => h("option", { value: v, selected: this.advisor.hw === v }, l)),
      );

      const advisorBox = h(
        "div",
        { class: "as-advisor" },
        h(
          "div",
          { class: "as-advisor-row" },
          h("span", { class: "as-advisor-title" }, "🤖 AutoML Attention Advisor"),
          modSel,
          goalSel,
          hwSel,
          h("button", { type: "button", class: "as-btn as-btn--primary", onclick: () => this.runAdvisor() }, "✨ Auto-Design Architecture"),
        ),
        h("p", { class: "as-advisor-note" }, this.advisorNote),
      );

      // 2. Live telemetry strip
      const telemetry = h(
        "div",
        { class: "as-telemetry" },
        h("div", { class: "as-metric" }, h("strong", {}, fmtNum(total)), h("span", {}, active < total ? `Total params (${fmtNum(active)} active MoE)` : "Total trainable parameters")),
        h("div", { class: "as-metric" }, h("strong", {}, `${this.spec.blocks.length} blocks`), h("span", {}, `${this.spec.modality.toUpperCase()} · ${this.spec.task}`)),
        h("div", { class: "as-metric" }, h("strong", {}, fmtBytes(trainBytes)), h("span", {}, "Est. F32 AdamW train memory")),
        h("div", { class: "as-metric" }, h("strong", {}, kv128k != null ? fmtBytes(kv128k) : "Bidirectional"), h("span", {}, kv128k != null ? "BF16 KV cache @ 128K" : "Non-autoregressive encoder")),
      );

      // 3. Left Palette (Presets + Draggable blocks)
      const presetBtns = PRESETS.map((p) =>
        h(
          "button",
          {
            type: "button",
            class: "as-preset-btn",
            onclick: () => {
              this.spec = p.spec();
              this.selectedBlock = 0;
              this.advisorNote = `Loaded built-in preset: ${p.label} (${p.sub}). Drag blocks to customize or download your Colab notebook below.`;
              this.render();
            },
          },
          h("strong", {}, p.label),
          h("small", {}, p.sub),
        ),
      );

      const dragItems = PALETTE_BLOCKS.map((pb) =>
        h(
          "div",
          {
            class: "as-drag-item",
            "data-kind": pb.kind,
            draggable: true,
            ondragstart: (e) => {
              this.dragPayload = { source: "palette", kind: pb.kind };
              e.dataTransfer.effectAllowed = "copy";
              e.dataTransfer.setData("text/plain", pb.kind);
            },
          },
          h("div", { class: "as-drag-meta" }, h("strong", {}, pb.title), h("small", {}, pb.sub)),
          h(
            "button",
            {
              type: "button",
              class: "as-btn",
              title: "Add block to stack",
              onclick: () => this.addBlock(pb.kind),
            },
            "+",
          ),
        ),
      );

      const palette = h(
        "aside",
        { class: "as-palette" },
        h("div", { class: "as-sec-title" }, "1-Click Common Architectures"),
        h("div", { class: "as-preset-list" }, presetBtns),
        h("div", { class: "as-sec-title" }, "Drag Attention Blocks → Canvas"),
        h("div", { class: "as-drag-list" }, dragItems),
      );

      // 4. Center Canvas (Stem → Draggable Block Stack → Output Head)
      const stemFields = [
        h(
          "label",
          { class: "as-field" },
          "Model Name",
          h("input", {
            class: "as-input",
            value: this.spec.name,
            oninput: (e) => {
              this.spec.name = e.target.value.replace(/[^a-zA-Z0-9_-]/g, "-") || "auto-model";
              this.refreshExport();
            },
          }),
        ),
        h(
          "label",
          { class: "as-field" },
          "Modality",
          h(
            "select",
            {
              class: "as-select",
              onchange: (e) => {
                this.spec.modality = e.target.value;
                this.spec.task = this.spec.modality === "text" ? "causal_lm" : "classification";
                this.render();
              },
            },
            ["text", "image", "audio", "video", "multimodal"].map((m) =>
              h("option", { value: m, selected: this.spec.modality === m }, m),
            ),
          ),
        ),
        h(
          "label",
          { class: "as-field" },
          "Task Head",
          h(
            "select",
            {
              class: "as-select",
              onchange: (e) => {
                this.spec.task = e.target.value;
                this.render();
              },
            },
            [
              ["causal_lm", "Causal LM"],
              ["classification", "Classification"],
              ["regression", "Regression"],
            ].map(([t, l]) => h("option", { value: t, selected: this.spec.task === t }, l)),
          ),
        ),
        h(
          "label",
          { class: "as-field" },
          "Hidden Dim (d)",
          h(
            "select",
            {
              class: "as-select",
              onchange: (e) => {
                this.spec.dim = parseInt(e.target.value, 10);
                this.render();
              },
            },
            [32, 64, 128, 256, 512, 1024].map((d) => h("option", { value: d, selected: this.spec.dim === d }, d)),
          ),
        ),
      ];

      if (this.spec.modality === "text") {
        stemFields.push(
          h(
            "label",
            { class: "as-field" },
            "Vocab Size",
            h("input", {
              type: "number",
              class: "as-input",
              min: 16,
              value: this.spec.vocab_size || 256,
              onchange: (e) => {
                this.spec.vocab_size = Math.max(16, parseInt(e.target.value, 10) || 256);
                this.render();
              },
            }),
          ),
        );
      } else if (this.spec.modality === "image" || this.spec.modality === "video") {
        stemFields.push(
          h(
            "label",
            { class: "as-field" },
            "Patch Size",
            h("input", {
              type: "number",
              class: "as-input",
              min: 1,
              value: this.spec.patch_size || 4,
              onchange: (e) => {
                this.spec.patch_size = Math.max(1, parseInt(e.target.value, 10) || 4);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "Num Classes",
            h("input", {
              type: "number",
              class: "as-input",
              min: 2,
              value: this.spec.num_classes || 4,
              onchange: (e) => {
                this.spec.num_classes = Math.max(2, parseInt(e.target.value, 10) || 4);
                this.render();
              },
            }),
          ),
        );
      } else if (this.spec.modality === "audio") {
        stemFields.push(
          h(
            "label",
            { class: "as-field" },
            "Mel Bins",
            h("input", {
              type: "number",
              class: "as-input",
              min: 8,
              value: this.spec.n_mels || 32,
              onchange: (e) => {
                this.spec.n_mels = Math.max(8, parseInt(e.target.value, 10) || 32);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "Num Classes",
            h("input", {
              type: "number",
              class: "as-input",
              min: 2,
              value: this.spec.num_classes || 4,
              onchange: (e) => {
                this.spec.num_classes = Math.max(2, parseInt(e.target.value, 10) || 4);
                this.render();
              },
            }),
          ),
        );
      } else {
        stemFields.push(
          h(
            "label",
            { class: "as-field" },
            "Stream A / B Dim",
            h("input", {
              type: "number",
              class: "as-input",
              min: 8,
              value: this.spec.stream_a_dim || 48,
              onchange: (e) => {
                this.spec.stream_a_dim = Math.max(8, parseInt(e.target.value, 10) || 48);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "Num Classes",
            h("input", {
              type: "number",
              class: "as-input",
              min: 2,
              value: this.spec.num_classes || 4,
              onchange: (e) => {
                this.spec.num_classes = Math.max(2, parseInt(e.target.value, 10) || 4);
                this.render();
              },
            }),
          ),
        );
      }

      const stemNode = h(
        "div",
        { class: "as-node as-node--stem" },
        h(
          "div",
          { class: "as-node-head" },
          h("span", { class: "as-node-title" }, "1. Modality Input Stem (ATDS v1)"),
          h("span", { class: "as-node-badge" }, {
            text: "input_ids: (B, seq) U32",
            image: "pixels: (B, C, H, W) F32",
            audio: "spectrograms: (B, mels, frames) F32",
            video: "frames: (B, T, C, H, W) F32",
            multimodal: "stream_a + stream_b F32",
          }[this.spec.modality]),
        ),
        h("div", { class: "as-form-grid" }, stemFields),
      );

      // Draggable block stack dropzone
      const dropzone = h("div", {
        class: "as-dropzone",
        ondragover: (e) => {
          e.preventDefault();
          dropzone.classList.add("is-over");
        },
        ondragleave: () => dropzone.classList.remove("is-over"),
        ondrop: (e) => {
          e.preventDefault();
          dropzone.classList.remove("is-over");
          if (this.dragPayload && this.dragPayload.source === "palette") {
            this.addBlock(this.dragPayload.kind);
          }
          this.dragPayload = null;
        },
      });

      this.spec.blocks.forEach((blk, idx) => {
        const isSel = this.selectedBlock === idx;
        const labelObj = PALETTE_BLOCKS.find((p) => p.kind === blk.attn) || { title: blk.attn };
        const summary = [
          `${blk.heads}Q` + (blk.kv_heads && blk.kv_heads !== blk.heads ? `/${blk.kv_heads}KV` : ""),
          `d_h=${blk.dim_head}`,
          blk.causal ? "causal" : "bidir",
          blk.rotary ? `RoPE` : "NoPE",
          blk.qk_norm ? "QK-Norm" : null,
          blk.attn === "local_swa" ? `W=${blk.window_size || 8}` : null,
          blk.attn === "mla" ? `c_kv=${blk.latent_kv}` : null,
          `FFN:${blk.ffn}`,
        ]
          .filter(Boolean)
          .join(" · ");

        const blockEl = h(
          "div",
          {
            class: "as-block" + (isSel ? " is-selected" : ""),
            "data-kind": blk.attn,
            draggable: true,
            ondragstart: (e) => {
              this.dragPayload = { source: "canvas", idx };
              e.dataTransfer.effectAllowed = "move";
            },
            ondragover: (e) => e.preventDefault(),
            ondrop: (e) => {
              e.preventDefault();
              e.stopPropagation();
              dropzone.classList.remove("is-over");
              if (!this.dragPayload) return;
              if (this.dragPayload.source === "palette") {
                this.addBlock(this.dragPayload.kind, idx);
              } else if (this.dragPayload.source === "canvas") {
                this.moveBlock(this.dragPayload.idx, idx);
              }
              this.dragPayload = null;
            },
            onclick: () => {
              if (this.selectedBlock !== idx) {
                this.selectedBlock = idx;
                this.render();
              }
            },
          },
          h(
            "div",
            { class: "as-block-top" },
            h("strong", {}, `Block ${idx + 1}: ${labelObj.title}`),
            h(
              "div",
              { class: "as-block-ctrls" },
              h("button", { type: "button", class: "as-btn", title: "Move up", onclick: (e) => { e.stopPropagation(); this.moveBlock(idx, idx - 1); } }, "↑"),
              h("button", { type: "button", class: "as-btn", title: "Move down", onclick: (e) => { e.stopPropagation(); this.moveBlock(idx, idx + 1); } }, "↓"),
              h("button", { type: "button", class: "as-btn", title: "Duplicate block", onclick: (e) => { e.stopPropagation(); this.spec.blocks.splice(idx + 1, 0, JSON.parse(JSON.stringify(blk))); this.selectedBlock = idx + 1; this.render(); } }, "⧉"),
              this.spec.blocks.length > 1
                ? h("button", { type: "button", class: "as-btn", title: "Remove block", onclick: (e) => { e.stopPropagation(); this.spec.blocks.splice(idx, 1); this.selectedBlock = Math.max(0, idx - 1); this.render(); } }, "×")
                : null,
            ),
          ),
          h("div", { class: "as-block-summary" }, summary),
          isSel ? this.renderBlockEditor(blk) : null,
        );
        dropzone.append(blockEl);
      });

      const headNode = h(
        "div",
        { class: "as-node as-node--head" },
        h(
          "div",
          { class: "as-node-head" },
          h("span", { class: "as-node-title" }, "3. Final Norm & Task Head"),
          h("span", { class: "as-node-badge" }, this.spec.task === "causal_lm" ? `logits: (B, seq, ${this.spec.vocab_size || 256})` : `logits: (B, ${this.spec.num_classes || 4})`),
        ),
        h(
          "div",
          { class: "as-form-grid" },
          h(
            "label",
            { class: "as-field" },
            "Final Norm",
            h(
              "select",
              {
                class: "as-select",
                onchange: (e) => {
                  this.spec.final_norm = e.target.value;
                  this.refreshExport();
                },
              },
              [
                ["rms_norm", "RMSNorm"],
                ["layer_norm", "LayerNorm"],
              ].map(([v, l]) => h("option", { value: v, selected: this.spec.final_norm === v }, l)),
            ),
          ),
          h(
            "label",
            { class: "as-field" },
            "Max Seq Len",
            h("input", {
              type: "number",
              class: "as-input",
              min: 16,
              value: this.spec.max_seq_len || 512,
              onchange: (e) => {
                this.spec.max_seq_len = Math.max(16, parseInt(e.target.value, 10) || 512);
                this.refreshExport();
              },
            }),
          ),
        ),
      );

      const canvas = h(
        "div",
        { class: "as-canvas" },
        stemNode,
        h("div", { class: "as-arrow" }, "↓  Drop attention blocks below (drag cards to reorder)"),
        dropzone,
        h("div", { class: "as-arrow" }, "↓"),
        headNode,
      );

      // 5. Export & Code Generation Panel
      this.exportPre = h("pre", { class: "as-code" });
      this.exportHost = this.buildExportPanel();

      this.root.append(advisorBox, telemetry, h("div", { class: "as-workspace" }, palette, canvas), this.exportHost);
      this.refreshExport();
    }

    renderBlockEditor(blk) {
      return h(
        "div",
        { class: "as-block-editor", onclick: (e) => e.stopPropagation() },
        h(
          "div",
          { class: "as-form-grid" },
          h(
            "label",
            { class: "as-field" },
            "Attention Mechanism",
            h(
              "select",
              {
                class: "as-select",
                onchange: (e) => {
                  blk.attn = e.target.value;
                  if (blk.attn === "diff_attn") blk.dim_head = Math.max(8, Math.floor(this.spec.dim / (blk.heads * 2)));
                  this.render();
                },
              },
              PALETTE_BLOCKS.map((p) => h("option", { value: p.kind, selected: blk.attn === p.kind }, p.title)),
            ),
          ),
          h(
            "label",
            { class: "as-field" },
            "Q Heads",
            h("input", {
              type: "number",
              class: "as-input",
              min: 1,
              value: blk.heads,
              onchange: (e) => {
                blk.heads = Math.max(1, parseInt(e.target.value, 10) || 4);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "KV Heads (GQA/MQA)",
            h("input", {
              type: "number",
              class: "as-input",
              min: 1,
              value: blk.kv_heads || blk.heads,
              onchange: (e) => {
                blk.kv_heads = Math.max(1, parseInt(e.target.value, 10) || 1);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "Head Dim",
            h("input", {
              type: "number",
              class: "as-input",
              min: 4,
              value: blk.dim_head,
              onchange: (e) => {
                blk.dim_head = Math.max(4, parseInt(e.target.value, 10) || 16);
                this.render();
              },
            }),
          ),
          h(
            "label",
            { class: "as-field" },
            "FFN / MLP",
            h(
              "select",
              {
                class: "as-select",
                onchange: (e) => {
                  blk.ffn = e.target.value;
                  this.render();
                },
              },
              [
                ["swiglu", "SwiGLU (Llama/Qwen)"],
                ["geglu", "GeGLU (Gemma)"],
                ["squared_relu", "Squared ReLU (Ergo)"],
                ["gelu", "Standard GELU"],
                ["moe", "Sparse MoE + Shared"],
              ].map(([v, l]) => h("option", { value: v, selected: blk.ffn === v }, l)),
            ),
          ),
          h(
            "label",
            { class: "as-field" },
            "Pre-Norm",
            h(
              "select",
              {
                class: "as-select",
                onchange: (e) => {
                  blk.norm = e.target.value;
                  this.render();
                },
              },
              [
                ["rms_norm", "RMSNorm"],
                ["layer_norm", "LayerNorm"],
              ].map(([v, l]) => h("option", { value: v, selected: blk.norm === v }, l)),
            ),
          ),
          blk.attn === "local_swa"
            ? h(
                "label",
                { class: "as-field" },
                "Window Size W",
                h("input", {
                  type: "number",
                  class: "as-input",
                  min: 2,
                  value: blk.window_size || 8,
                  onchange: (e) => {
                    blk.window_size = Math.max(2, parseInt(e.target.value, 10) || 8);
                    this.render();
                  },
                }),
              )
            : null,
          blk.attn === "mla"
            ? h(
                "label",
                { class: "as-field" },
                "Latent KV Dim",
                h("input", {
                  type: "number",
                  class: "as-input",
                  min: 8,
                  value: blk.latent_kv || 24,
                  onchange: (e) => {
                    blk.latent_kv = Math.max(8, parseInt(e.target.value, 10) || 24);
                    this.render();
                  },
                }),
              )
            : null,
          h(
            "label",
            { class: "as-field-inline" },
            h("input", {
              type: "checkbox",
              checked: blk.causal,
              onchange: (e) => {
                blk.causal = e.target.checked;
                this.render();
              },
            }),
            "Causal",
          ),
          h(
            "label",
            { class: "as-field-inline" },
            h("input", {
              type: "checkbox",
              checked: blk.rotary,
              onchange: (e) => {
                blk.rotary = e.target.checked;
                this.render();
              },
            }),
            "RoPE (uncheck = NoPE)",
          ),
          h(
            "label",
            { class: "as-field-inline" },
            h("input", {
              type: "checkbox",
              checked: blk.qk_norm,
              onchange: (e) => {
                blk.qk_norm = e.target.checked;
                this.render();
              },
            }),
            "QK-Norm",
          ),
        ),
      );
    }

    buildExportPanel() {
      const tabs = [
        ["colab", "🚀 Google Colab (.ipynb)"],
        ["rust", "🦀 Rust Train & Deploy"],
        ["data", "📦 Data Prep (ATDS v1)"],
        ["json", "📄 spec.json"],
      ].map(([k, label]) =>
        h(
          "button",
          {
            type: "button",
            class: "as-tab",
            "aria-selected": String(this.exportTab === k),
            onclick: () => {
              this.exportTab = k;
              this.render();
            },
          },
          label,
        ),
      );

      const copyBtn = h(
        "button",
        {
          type: "button",
          class: "as-btn",
          onclick: () => copyText(this.activeCode(), copyBtn),
        },
        "📋 Copy",
      );

      const dlColabBtn = h(
        "button",
        {
          type: "button",
          class: "as-btn as-btn--colab",
          onclick: () => downloadFile(`${this.spec.name}_colab.ipynb`, generateColabNotebook(this.spec), "application/x-ipynb+json"),
        },
        "⬇️ Download Colab .ipynb",
      );

      const dlSpecBtn = h(
        "button",
        {
          type: "button",
          class: "as-btn",
          onclick: () => downloadFile(`${this.spec.name}.spec.json`, serializeSpec(this.spec), "application/json"),
        },
        "⬇️ spec.json",
      );

      const openColabLink = h(
        "a",
        {
          class: "as-btn as-btn--primary",
          href: COLAB_TEMPLATE_URL,
          target: "_blank",
          rel: "noopener",
        },
        "▶ Open in Google Colab ↗",
      );

      return h(
        "section",
        { class: "as-export" },
        h(
          "div",
          { class: "as-export-bar" },
          h("div", { class: "as-tabs", role: "tablist" }, tabs),
          h("div", { class: "as-export-actions" }, dlColabBtn, dlSpecBtn, copyBtn, openColabLink),
        ),
        this.exportPre,
      );
    }

    activeCode() {
      if (this.exportTab === "rust") return generateRustCode(this.spec);
      if (this.exportTab === "data") return generateDataPrepCode(this.spec);
      if (this.exportTab === "json") return serializeSpec(this.spec);
      return (
        `# One-Click Google Colab Pipeline for "${this.spec.name}"\n` +
        `# Click "⬇️ Download Colab .ipynb" above and upload to https://colab.research.google.com\n` +
        `# OR click "▶ Open in Google Colab ↗" and paste your spec.json into Step 2!\n\n` +
        `# What the generated .ipynb runs automatically:\n` +
        `#   Cell 1: Installs Rust toolchain (1.85+) & clones attention-rs (auto-detects CUDA GPU)\n` +
        `#   Cell 2: Writes your exact drag-and-drop spec.json (${this.spec.blocks.length} blocks, ${this.spec.modality}/${this.spec.task})\n` +
        `#   Cell 3: Converts your data into standardized ATDS v1 (manifest.json + *.safetensors)\n` +
        `#   Cell 4: Trains in pure Rust, evaluates test accuracy/loss, & fine-tunes with frozen early blocks\n` +
        `#   Cell 5: Runs native Rust deployment inference & downloads your self-describing .safetensors weights\n\n` +
        `# Preview of embedded work/spec.json:\n` +
        serializeSpec(this.spec)
      );
    }

    refreshExport() {
      if (this.exportPre) this.exportPre.textContent = this.activeCode();
    }
  }

  function boot() {
    const root = document.getElementById("auto-studio");
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    try {
      new AutoStudio(root);
    } catch (e) {
      console.error("auto-studio", e);
      root.innerHTML = `<p style="color:#c62828">AutoTransformer Studio failed to load: ${e.message}</p>`;
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else setTimeout(boot, 0);
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(() => setTimeout(boot, 0));
  }
})();
