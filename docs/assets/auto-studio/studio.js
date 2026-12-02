/* AutoTransformer Studio — Clean 3-Step Guided Drag-and-Drop AutoML UI
 * Step 1: Choose Modality, Blueprint & Hardware
 * Step 2: Visual Drag-and-Drop Block Canvas (progressive disclosure)
 * Step 3: 1-Click Google Colab .ipynb, Rust Train/Deploy, ATDS v1 Data Prep & spec.json */

(function () {
  "use strict";

  const COLAB_TEMPLATE_URL =
    "https://colab.research.google.com/github/anas-rz/attention-rs/blob/main/notebooks/auto_transformer_colab.ipynb";

  const MODALITIES = [
    { id: "text", icon: "📝", label: "Text / Code", sub: "Causal LM & reasoning" },
    { id: "image", icon: "🖼️", label: "Image", sub: "Patchify ViT vision" },
    { id: "audio", icon: "🎧", label: "Audio", sub: "Mel-spectrogram AST" },
    { id: "video", icon: "🎬", label: "Video", sub: "Tubelet space-time" },
    { id: "multimodal", icon: "✨", label: "Multimodal", sub: "Dual-stream MMDiT" },
  ];

  const PALETTE_BLOCKS = [
    { kind: "mha", title: "MHA / GQA / MQA", sub: "RoPE · QK-Norm · Softcap" },
    { kind: "mla", title: "DeepSeek MLA", sub: "Latent KV compression" },
    { kind: "local_swa", title: "Local Sliding Window", sub: "Capped O(W) ring buffer" },
    { kind: "diff_attn", title: "Differential Attention", sub: "Noise-cancelling dual-softmax" },
    { kind: "gated_delta", title: "Gated DeltaNet", sub: "Constant O(d²) memory" },
    { kind: "linear", title: "Chunkwise Linear", sub: "O(n·d²) parallel scan" },
    { kind: "performer", title: "Performer (FAVOR+)", sub: "Random feature kernel" },
    { kind: "mmdit", title: "MMDiT Dual-Stream", sub: "Joint two-modality attn" },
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
      modality: "text",
      label: "Amazon Ergo (1.1T style)",
      badge: "3:1 SWA + NoPE",
      desc: "75% local sliding-window layers + 25% global NoPE layers with QK-Norm and Squared-ReLU MoE for 1M-token contexts.",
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
      id: "deepseek-mla",
      modality: "text",
      label: "DeepSeek-V3 MLA",
      badge: "~57× smaller KV",
      desc: "Multi-Head Latent Attention compresses K/V into a low-rank latent with zero-decompression MlaCache + Sparse MoE.",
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
      id: "llama3",
      modality: "text",
      label: "Llama 3.1 Decoder",
      badge: "Classic GQA",
      desc: "Battle-tested HuggingFace contiguous GQA + high-base RoPE + RMSNorm + SwiGLU. Great for FlashAttn-2 & Metal SDPA.",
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
      id: "qwen3-next",
      modality: "text",
      label: "Qwen3-Next Hybrid",
      badge: "O(d²) State",
      desc: "3:1 Gated DeltaNet linear recurrence + full QK-Norm GQA. Constant memory on 75% of layers for ultra-fast edge & long-context decode.",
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
      modality: "text",
      label: "Microsoft Diff Transformer",
      badge: "Noise-Free",
      desc: "Dual-softmax subtraction actively cancels attention noise for sharper retrieval and fewer hallucinations.",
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
      modality: "image",
      label: "Vision Transformer (ViT)",
      badge: "Patchify + QK-Norm",
      desc: "Strided Conv2d patch stem + bidirectional QK-Norm MHA encoder with mean-pooled classification head.",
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
      modality: "audio",
      label: "Audio Spectrogram (AST)",
      badge: "Linear + MHA",
      desc: "Mel-spectrogram patch stem + chunkwise linear & QK-Norm attention for speech, music, and sound event classification.",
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
      modality: "video",
      label: "Video Transformer",
      badge: "Tubelet 5D",
      desc: "Processes (B, T, C, H, W) video clips into spatio-temporal patch sequences with QK-Norm attention.",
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
      modality: "multimodal",
      label: "FLUX / SD3 MMDiT",
      badge: "Dual-Stream",
      desc: "Joint bidirectional attention across two distinct modalities (e.g. text + image/audio) with independent Q/K/V and per-stream QK-Norm.",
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
    if (spec.modality === "text") total += (spec.vocab_size || 256) * d;
    else if (spec.modality === "image" || spec.modality === "video") total += (spec.in_channels || 3) * (spec.patch_size || 4) ** 2 * d;
    else if (spec.modality === "audio") total += (spec.patch_size || 4) ** 2 * d;
    else total += ((spec.stream_a_dim || d) + (spec.stream_b_dim || d)) * d;
    total += d * (spec.task === "causal_lm" ? spec.vocab_size || 256 : spec.num_classes || 4);

    for (const b of spec.blocks) {
      const inner = b.heads * b.dim_head;
      const kvInner = (b.kv_heads || b.heads) * b.dim_head;
      let attnP = d * (inner + 2 * kvInner) + inner * d;
      if (b.attn === "mla") {
        const lq = b.latent_q || Math.floor(d / 2);
        const lkv = b.latent_kv || Math.floor(d / 2);
        attnP = d * (lq + lkv) + lq * inner + lkv * (2 * inner) + inner * d;
      } else if (b.attn === "mmdit") attnP = 2 * (d * 3 * inner + inner * d);
      const h = d * (b.ffn_mult || 3);
      let ffnP = 2 * d * h;
      if (b.ffn === "swiglu" || b.ffn === "geglu") ffnP = 3 * d * h;
      else if (b.ffn === "moe") ffnP = d * (b.moe_experts || 4) + ((b.moe_experts || 4) + 1) * 2 * d * Math.max(d, Math.floor(h / 2));
      if (spec.modality === "multimodal" && b.attn === "mmdit") ffnP *= 2;
      total += attnP + ffnP + 2 * d;
    }
    return total;
  }

  function fmtNum(n) {
    if (n >= 1e9) return (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (n >= 1e3) return (n / 1e3).toFixed(1) + "K";
    return String(n);
  }

  function serializeSpec(spec) {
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
// attention-rs = { git = "https://github.com/anas-rz/attention-rs" } # optional: features = ["cuda"] or ["metal"]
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

    let (_manifest, train_split) = DatasetSplit::load_from_dir("work/data", "train", &Device::Cpu)?;
    let (_, test_split) = DatasetSplit::load_from_dir("work/data", "test", &Device::Cpu)?;

    let varmap = VarMap::new();
    let model = AutoTransformer::from_spec(spec.clone(), VarBuilder::from_varmap(&varmap, DType::F32, &dev))?;
    let report = train_model(&model, &varmap, &train_split, &TrainConfig {
        epochs: 10, batch_size: 16, lr: 3e-3, ..Default::default()
    }, &dev)?;
    println!("Trained {} params: loss {:.4} -> {:.4}",
        report.trainable_params, report.epoch_losses[0], report.epoch_losses.last().unwrap());

    let metrics = evaluate_model(&model, &test_split, 16, &dev)?;
    println!("Test loss: {:.4}, accuracy: {:?}", metrics.loss, metrics.accuracy);
    save_checkpoint("work/${spec.name}.safetensors", &spec, &varmap)?;

    // Reload for selective fine-tuning (freeze stem + block 0) & single-binary deployment
    let (deployed, ft_vm) = load_checkpoint("work/${spec.name}.safetensors", DType::F32, &dev)?;
    let _ft = train_model(&deployed, &ft_vm, &train_split, &TrainConfig {
        epochs: 3, batch_size: 16, lr: 1e-3,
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
      return `# Standardized ATDS v1 Data Prep — Text (Causal LM)
# CLI shortcut: python3 python/auto_transformer/prepare_data.py text --input corpus.txt --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

raw = Path("corpus.txt").read_bytes() if Path("corpus.txt").exists() else (
    b"attention-rs trains transformers in pure Rust on Colab or local GPUs. " * 300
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
      return `# Standardized ATDS v1 Data Prep — Image Classification
# CLI shortcut: python3 python/auto_transformer/prepare_data.py image --input ./images/ --size 32 --out work/data

import json, numpy as np
from pathlib import Path
from safetensors.numpy import save_file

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
      return `# Standardized ATDS v1 Data Prep — Audio Spectrograms
# CLI shortcut: python3 python/auto_transformer/prepare_data.py audio --input ./wavs/ --n-mels ${spec.n_mels || 32} --out work/data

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
      return `# Standardized ATDS v1 Data Prep — Video Clips (frames: [N, T, C, H, W])
# CLI shortcut: python3 python/auto_transformer/prepare_data.py video --synthetic --out work/data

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
    return `# Standardized ATDS v1 Data Prep — Multimodal Dual-Stream (stream_a + stream_b)
# CLI shortcut: python3 python/auto_transformer/prepare_data.py multimodal --input pairs.npz --out work/data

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
    return JSON.stringify(
      {
        nbformat: 4,
        nbformat_minor: 4,
        metadata: {
          colab: { name: `${spec.name}_colab.ipynb`, provenance: [] },
          kernelspec: { display_name: "Python 3", name: "python3" },
        },
        cells: [
          cell("markdown", [
            `# ${spec.name} — AutoTransformer Google Colab Pipeline\n\n`,
            `Exported from **attention-rs AutoTransformer Studio** (\`${spec.modality}\` / \`${spec.task}\` / \`${spec.blocks.length}\` blocks).`,
          ]),
          cell("code", [
            "#@title 1. Setup Rust & attention-rs\n",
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
            "#@title 2. Write your drag-and-drop ModelSpec (work/spec.json)\n",
            "from pathlib import Path\n",
            "Path('work').mkdir(exist_ok=True)\n",
            `Path('work/spec.json').write_text(r'''${specJson}''')\n`,
            "print('Saved work/spec.json')\n",
          ]),
          cell("code", [
            `#@title 3. Prepare ATDS v1 dataset (${spec.modality})\n`,
            ...dataScript.split("\n").map((l) => l + "\n"),
          ]),
          cell("code", [
            "#@title 4. Train, Test, Fine-Tune & Save Weights (.safetensors)\n",
            "EPOCHS = 10 #@param {type:'integer'}\n",
            "USE_CUDA = False #@param {type:'boolean'}\n",
            "feat = '--features cuda' if USE_CUDA else ''\n",
            "dev = '--cuda' if USE_CUDA else ''\n",
            "!cargo run --release {feat} --example auto_transformer -- train --spec work/spec.json --data work/data --epochs {EPOCHS} {dev} --out work/model.safetensors\n",
            "!cargo run --release {feat} --example auto_transformer -- eval --checkpoint work/model.safetensors --data work/data --split test {dev}\n",
            "!cargo run --release {feat} --example auto_transformer -- finetune --checkpoint work/model.safetensors --data work/data --freeze-blocks 1 --epochs 4 {dev} --out work/model_ft.safetensors\n",
          ]),
          cell("code", [
            "#@title 5. Run Rust Inference & Download Weights\n",
            "!cargo run --release --example auto_transformer -- infer --checkpoint work/model_ft.safetensors --data work/data --prompt 65,116,116,101 --steps 12\n",
            "try:\n",
            "    from google.colab import files\n",
            "    files.download('work/model_ft.safetensors')\n",
            "except ImportError:\n",
            "    print('Saved at work/model_ft.safetensors')\n",
          ]),
        ],
      },
      null,
      2,
    );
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
      btn.textContent = "✓ Copied";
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
      this.step = 1; // 1: Blueprint, 2: Blocks, 3: Launch
      this.modality = "text";
      this.activePreset = "amazon-ergo";
      this.hw = "cpu"; // "cpu" | "t4" | "a100"
      this.spec = PRESETS[0].spec();
      this.selectedBlock = null;
      this.editStem = false;
      this.exportTab = "rust"; // "rust" | "data" | "json"
      this.dragPayload = null;
      this.render();
    }

    selectPreset(id) {
      const p = PRESETS.find((x) => x.id === id) || PRESETS[0];
      this.activePreset = p.id;
      this.modality = p.modality;
      this.spec = p.spec();
      this.applyHardwareSizing();
      this.selectedBlock = null;
      this.render();
    }

    applyHardwareSizing() {
      const targetDim = this.hw === "a100" ? 256 : this.hw === "t4" ? 128 : 64;
      const heads = this.hw === "a100" ? 8 : 4;
      this.spec.dim = targetDim;
      this.spec.blocks.forEach((b) => {
        b.heads = heads;
        if (b.kv_heads) b.kv_heads = Math.min(b.kv_heads, heads);
        b.dim_head = b.attn === "diff_attn" ? Math.max(8, Math.floor(targetDim / (heads * 2))) : Math.floor(targetDim / heads);
        if (b.attn === "mla") {
          b.latent_q = Math.floor(targetDim / 2);
          b.latent_kv = Math.max(24, Math.floor(targetDim / 3));
        }
      });
    }

    addBlock(kind, insertIdx) {
      const d = this.spec.dim || 64;
      const heads = Math.max(2, Math.min(8, Math.floor(d / 16)));
      const dh = kind === "diff_attn" ? Math.max(8, Math.floor(d / (heads * 2))) : Math.max(8, Math.floor(d / heads));
      const blk = mkBlock({
        attn: kind,
        heads,
        kv_heads: kind === "mha" || kind === "diff_attn" ? Math.max(1, Math.floor(heads / 2)) : heads,
        dim_head: dh,
        causal: this.spec.task === "causal_lm",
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

      const totalParams = estimateParams(this.spec);

      const stepBtn = (num, label) =>
        h(
          "button",
          {
            type: "button",
            class: "as-step-btn" + (this.step === num ? " is-active" : ""),
            onclick: () => {
              this.step = num;
              this.render();
            },
          },
          h("span", { class: "as-step-dot" }, num),
          label,
        );

      const topbar = h(
        "div",
        { class: "as-topbar" },
        h(
          "div",
          { class: "as-stepper", role: "tablist" },
          stepBtn(1, "Choose Blueprint"),
          h("span", { class: "as-step-sep" }, "→"),
          stepBtn(2, "Design Blocks"),
          h("span", { class: "as-step-sep" }, "→"),
          stepBtn(3, "Launch & Export"),
        ),
        h(
          "div",
          { class: "as-summary-pill" },
          h("strong", {}, this.spec.name),
          "·",
          `${fmtNum(totalParams)} params`,
          "·",
          `${this.spec.blocks.length} blocks`,
        ),
      );

      const stage = h("div", { class: "as-stage" });
      if (this.step === 1) stage.append(this.renderStep1());
      else if (this.step === 2) stage.append(this.renderStep2());
      else stage.append(this.renderStep3());

      this.root.append(h("div", { class: "as-shell" }, topbar, stage));
    }

    renderStep1() {
      const modCards = MODALITIES.map((m) =>
        h(
          "button",
          {
            type: "button",
            class: "as-mod-card" + (this.modality === m.id ? " is-active" : ""),
            onclick: () => {
              this.modality = m.id;
              const first = PRESETS.find((p) => p.modality === m.id);
              if (first) this.selectPreset(first.id);
              else this.render();
            },
          },
          h("span", { class: "as-mod-icon" }, m.icon),
          h("strong", {}, m.label),
          h("small", {}, m.sub),
        ),
      );

      const matching = PRESETS.filter((p) => p.modality === this.modality);
      const presetCards = matching.map((p) =>
        h(
          "button",
          {
            type: "button",
            class: "as-preset-card" + (this.activePreset === p.id ? " is-active" : ""),
            onclick: () => this.selectPreset(p.id),
          },
          h("div", { class: "as-preset-top" }, h("strong", {}, p.label), h("span", { class: "as-badge as-badge--accent" }, p.badge)),
          h("p", {}, p.desc),
        ),
      );

      const hwPills = [
        ["cpu", "Fast CPU / Quick Demo (d=64)"],
        ["t4", "Free Google Colab T4 (d=128)"],
        ["a100", "Colab A100 GPU (d=256)"],
      ].map(([k, label]) =>
        h(
          "button",
          {
            type: "button",
            class: "as-pill-btn" + (this.hw === k ? " is-active" : ""),
            onclick: () => {
              this.hw = k;
              this.applyHardwareSizing();
              this.render();
            },
          },
          label,
        ),
      );

      return h(
        "div",
        {},
        h("div", { class: "as-section-kicker" }, "1. Pick your modality"),
        h("div", { class: "as-mod-grid" }, modCards),
        h("div", { class: "as-section-kicker" }, "2. Choose a proven attention blueprint"),
        h("div", { class: "as-preset-grid" }, presetCards),
        h(
          "div",
          { class: "as-hw-row" },
          h("div", { class: "as-hw-pills" }, h("span", { class: "as-section-kicker", style: "margin:0 0.4rem 0 0" }, "Hardware:"), hwPills),
          h(
            "div",
            { style: "display:flex;gap:0.55rem;flex-wrap:wrap" },
            h("button", { type: "button", class: "as-btn", onclick: () => { this.step = 3; this.render(); } }, "🚀 Skip to Colab →"),
            h("button", { type: "button", class: "as-btn as-btn--primary", onclick: () => { this.step = 2; this.render(); } }, "Customize Blocks →"),
          ),
        ),
      );
    }

    renderStep2() {
      const trayTiles = PALETTE_BLOCKS.map((pb) =>
        h(
          "div",
          {
            class: "as-drag-tile",
            "data-kind": pb.kind,
            draggable: true,
            ondragstart: (e) => {
              this.dragPayload = { source: "palette", kind: pb.kind };
              e.dataTransfer.effectAllowed = "copy";
              e.dataTransfer.setData("text/plain", pb.kind);
            },
          },
          h("div", {}, h("strong", {}, pb.title), h("small", {}, pb.sub)),
          h("button", { type: "button", class: "as-btn as-btn--sm", title: "Add block", onclick: () => this.addBlock(pb.kind) }, "+"),
        ),
      );

      const tray = h(
        "aside",
        { class: "as-tray" },
        h("div", { class: "as-section-kicker" }, "Drag blocks onto canvas"),
        h("div", { class: "as-tray-list" }, trayTiles),
      );

      // Compact collapsible Input Stem bar
      const stemSummary = `${this.spec.modality.toUpperCase()} · d=${this.spec.dim} · ${this.spec.task === "causal_lm" ? "vocab " + (this.spec.vocab_size || 256) : (this.spec.num_classes || 4) + " classes"}`;
      const stemBar = h(
        "div",
        { class: "as-bar-node" },
        h(
          "div",
          { class: "as-bar-head" },
          h("div", { class: "as-bar-title" }, "Input Stem", h("span", { class: "as-badge" }, stemSummary)),
          h(
            "button",
            {
              type: "button",
              class: "as-btn as-btn--sm as-btn--ghost",
              onclick: () => {
                this.editStem = !this.editStem;
                this.render();
              },
            },
            this.editStem ? "Done ▴" : "Edit stem ▾",
          ),
        ),
        this.editStem
          ? h(
              "div",
              { class: "as-editor" },
              h(
                "div",
                { class: "as-form-grid" },
                h("label", { class: "as-field" }, "Model Name", h("input", { class: "as-input", value: this.spec.name, onchange: (e) => { this.spec.name = e.target.value.replace(/[^a-zA-Z0-9_-]/g, "-") || "auto-model"; this.render(); } })),
                h(
                  "label",
                  { class: "as-field" },
                  "Hidden Dim (d)",
                  h(
                    "select",
                    { class: "as-select", onchange: (e) => { this.spec.dim = parseInt(e.target.value, 10); this.render(); } },
                    [32, 64, 128, 256, 512].map((d) => h("option", { value: d, selected: this.spec.dim === d }, d)),
                  ),
                ),
                this.spec.task === "causal_lm"
                  ? h("label", { class: "as-field" }, "Vocab Size", h("input", { type: "number", class: "as-input", min: 16, value: this.spec.vocab_size || 256, onchange: (e) => { this.spec.vocab_size = Math.max(16, parseInt(e.target.value, 10) || 256); this.render(); } }))
                  : h("label", { class: "as-field" }, "Num Classes", h("input", { type: "number", class: "as-input", min: 2, value: this.spec.num_classes || 4, onchange: (e) => { this.spec.num_classes = Math.max(2, parseInt(e.target.value, 10) || 4); this.render(); } })),
              ),
            )
          : null,
      );

      // Draggable Block Stack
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
          if (this.dragPayload && this.dragPayload.source === "palette") this.addBlock(this.dragPayload.kind);
          this.dragPayload = null;
        },
      });

      this.spec.blocks.forEach((blk, idx) => {
        const isSel = this.selectedBlock === idx;
        const meta = PALETTE_BLOCKS.find((p) => p.kind === blk.attn) || { title: blk.attn };
        const pills = [
          `${blk.heads}Q` + (blk.kv_heads && blk.kv_heads !== blk.heads ? `/${blk.kv_heads}KV` : ""),
          blk.rotary ? "RoPE" : "NoPE",
          blk.attn === "local_swa" ? `W=${blk.window_size || 8}` : null,
          blk.attn === "mla" ? `c_kv=${blk.latent_kv}` : null,
          blk.qk_norm ? "QK-Norm" : null,
          blk.ffn.toUpperCase(),
        ].filter(Boolean);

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
              if (this.dragPayload.source === "palette") this.addBlock(this.dragPayload.kind, idx);
              else if (this.dragPayload.source === "canvas") this.moveBlock(this.dragPayload.idx, idx);
              this.dragPayload = null;
            },
            onclick: () => {
              this.selectedBlock = isSel ? null : idx;
              this.render();
            },
          },
          h(
            "div",
            { class: "as-block-row" },
            h(
              "div",
              { class: "as-block-left" },
              h("span", { class: "as-grip", title: "Drag to reorder" }, "⋮⋮"),
              h("strong", {}, `Layer ${idx + 1} · ${meta.title}`),
              h("div", { class: "as-block-pills" }, pills.map((p) => h("span", { class: "as-badge" }, p))),
            ),
            h(
              "div",
              { class: "as-block-ctrls" },
              h("button", { type: "button", class: "as-btn as-btn--sm as-btn--ghost", title: "Move up", onclick: (e) => { e.stopPropagation(); this.moveBlock(idx, idx - 1); } }, "↑"),
              h("button", { type: "button", class: "as-btn as-btn--sm as-btn--ghost", title: "Move down", onclick: (e) => { e.stopPropagation(); this.moveBlock(idx, idx + 1); } }, "↓"),
              h("button", { type: "button", class: "as-btn as-btn--sm as-btn--ghost", title: "Duplicate", onclick: (e) => { e.stopPropagation(); this.spec.blocks.splice(idx + 1, 0, JSON.parse(JSON.stringify(blk))); this.selectedBlock = idx + 1; this.render(); } }, "⧉"),
              this.spec.blocks.length > 1
                ? h("button", { type: "button", class: "as-btn as-btn--sm as-btn--ghost", title: "Delete", onclick: (e) => { e.stopPropagation(); this.spec.blocks.splice(idx, 1); this.selectedBlock = null; this.render(); } }, "×")
                : null,
            ),
          ),
          isSel ? this.renderFocusedEditor(blk) : null,
        );
        dropzone.append(blockEl);
      });

      const headBar = h(
        "div",
        { class: "as-bar-node" },
        h(
          "div",
          { class: "as-bar-head" },
          h("div", { class: "as-bar-title" }, "Output Head", h("span", { class: "as-badge" }, `${this.spec.final_norm === "rms_norm" ? "RMSNorm" : "LayerNorm"} → ${this.spec.task === "causal_lm" ? "LM Logits (" + (this.spec.vocab_size || 256) + ")" : "Classes (" + (this.spec.num_classes || 4) + ")"}`)),
        ),
      );

      const canvas = h("div", { class: "as-canvas" }, stemBar, dropzone, headBar);

      return h(
        "div",
        {},
        h("div", { class: "as-builder" }, tray, canvas),
        h(
          "div",
          { class: "as-footer-actions" },
          h("button", { type: "button", class: "as-btn as-btn--ghost", onclick: () => { this.step = 1; this.render(); } }, "← Back to Blueprints"),
          h("button", { type: "button", class: "as-btn as-btn--primary", onclick: () => { this.step = 3; this.render(); } }, "Continue to Launch & Colab →"),
        ),
      );
    }

    renderFocusedEditor(blk) {
      return h(
        "div",
        { class: "as-editor", onclick: (e) => e.stopPropagation() },
        h(
          "div",
          { class: "as-form-grid" },
          h(
            "label",
            { class: "as-field" },
            "Attention",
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
            "FFN",
            h(
              "select",
              { class: "as-select", onchange: (e) => { blk.ffn = e.target.value; this.render(); } },
              [
                ["swiglu", "SwiGLU"],
                ["geglu", "GeGLU"],
                ["squared_relu", "Squared ReLU"],
                ["gelu", "GELU MLP"],
                ["moe", "Sparse MoE"],
              ].map(([v, l]) => h("option", { value: v, selected: blk.ffn === v }, l)),
            ),
          ),
          h("label", { class: "as-field" }, "Q Heads", h("input", { type: "number", class: "as-input", min: 1, value: blk.heads, onchange: (e) => { blk.heads = Math.max(1, parseInt(e.target.value, 10) || 4); this.render(); } })),
          h("label", { class: "as-field" }, "KV Heads", h("input", { type: "number", class: "as-input", min: 1, value: blk.kv_heads || blk.heads, onchange: (e) => { blk.kv_heads = Math.max(1, parseInt(e.target.value, 10) || 1); this.render(); } })),
        ),
        h(
          "div",
          { class: "as-check-row" },
          h("label", { class: "as-check" }, h("input", { type: "checkbox", checked: blk.rotary, onchange: (e) => { blk.rotary = e.target.checked; this.render(); } }), "RoPE (uncheck for NoPE)"),
          h("label", { class: "as-check" }, h("input", { type: "checkbox", checked: blk.qk_norm, onchange: (e) => { blk.qk_norm = e.target.checked; this.render(); } }), "QK-Norm"),
          h("label", { class: "as-check" }, h("input", { type: "checkbox", checked: blk.causal, onchange: (e) => { blk.causal = e.target.checked; this.render(); } }), "Causal mask"),
        ),
        h(
          "details",
          { class: "as-adv-details" },
          h("summary", {}, "Advanced layer knobs (Head dim, Window W, Latent KV, Norm)"),
          h(
            "div",
            { class: "as-form-grid", style: "margin-top:0.55rem" },
            h("label", { class: "as-field" }, "Head Dim", h("input", { type: "number", class: "as-input", min: 4, value: blk.dim_head, onchange: (e) => { blk.dim_head = Math.max(4, parseInt(e.target.value, 10) || 16); this.render(); } })),
            blk.attn === "local_swa"
              ? h("label", { class: "as-field" }, "Window W", h("input", { type: "number", class: "as-input", min: 2, value: blk.window_size || 8, onchange: (e) => { blk.window_size = Math.max(2, parseInt(e.target.value, 10) || 8); this.render(); } }))
              : null,
            blk.attn === "mla"
              ? h("label", { class: "as-field" }, "Latent KV Dim", h("input", { type: "number", class: "as-input", min: 8, value: blk.latent_kv || 24, onchange: (e) => { blk.latent_kv = Math.max(8, parseInt(e.target.value, 10) || 24); this.render(); } }))
              : null,
            h(
              "label",
              { class: "as-field" },
              "Pre-Norm",
              h(
                "select",
                { class: "as-select", onchange: (e) => { blk.norm = e.target.value; this.render(); } },
                [
                  ["rms_norm", "RMSNorm"],
                  ["layer_norm", "LayerNorm"],
                ].map(([v, l]) => h("option", { value: v, selected: blk.norm === v }, l)),
              ),
            ),
          ),
        ),
      );
    }

    renderStep3() {
      const code =
        this.exportTab === "rust"
          ? generateRustCode(this.spec)
          : this.exportTab === "data"
            ? generateDataPrepCode(this.spec)
            : serializeSpec(this.spec);

      const copyBtn = h("button", { type: "button", class: "as-btn as-btn--sm", onclick: () => copyText(code, copyBtn) }, "📋 Copy code");

      return h(
        "div",
        {},
        h(
          "div",
          { class: "as-launch-hero" },
          h(
            "div",
            {},
            h("h3", {}, `Your ${this.spec.name} pipeline is ready to train`),
            h(
              "p",
              {},
              `Includes your exact ${this.spec.blocks.length}-block ${this.spec.modality} architecture, standardized ATDS v1 data prep, pure-Rust training, test eval, selective fine-tuning, and .safetensors export.`,
            ),
          ),
          h(
            "div",
            { class: "as-launch-btns" },
            h(
              "button",
              {
                type: "button",
                class: "as-btn as-btn--colab",
                onclick: () => downloadFile(`${this.spec.name}_colab.ipynb`, generateColabNotebook(this.spec), "application/x-ipynb+json"),
              },
              "⬇️ Download 1-Click Colab (.ipynb)",
            ),
            h("a", { class: "as-btn as-btn--primary", href: COLAB_TEMPLATE_URL, target: "_blank", rel: "noopener" }, "▶ Open in Google Colab ↗"),
            h("button", { type: "button", class: "as-btn", onclick: () => downloadFile(`${this.spec.name}.spec.json`, serializeSpec(this.spec), "application/json") }, "⬇️ spec.json"),
          ),
        ),
        h(
          "div",
          { class: "as-code-header" },
          h(
            "div",
            { class: "as-tabs", role: "tablist" },
            [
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
            ),
          ),
          copyBtn,
        ),
        h("pre", { class: "as-code" }, h("code", {}, code)),
        h(
          "div",
          { class: "as-footer-actions" },
          h("button", { type: "button", class: "as-btn as-btn--ghost", onclick: () => { this.step = 2; this.render(); } }, "← Back to Block Canvas"),
          h("button", { type: "button", class: "as-btn as-btn--ghost", onclick: () => { this.step = 1; this.render(); } }, "Start Over with Another Modality"),
        ),
      );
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
      root.innerHTML = `<p style="color:#dc2626">AutoTransformer Studio failed to load: ${e.message}</p>`;
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else setTimeout(boot, 0);
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(() => setTimeout(boot, 0));
  }
})();
