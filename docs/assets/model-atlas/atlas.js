/* Real-World Model Attention Atlas — 100% client-side, zero external dependencies.
 * Mounts on #model-atlas (docs/models.md & docs/assets/model-atlas/offline.html). */

(function () {
  "use strict";

  const DOMAINS = [
    ["all", "All models"],
    ["llm", "LLMs"],
    ["hybrid", "Hybrid / Sparse / Linear"],
    ["multimodal", "Multimodal & Diffusion"],
    ["vision", "Vision & Video"],
    ["bio", "Science & Bio"],
  ];

  const FEATURES = [
    ["all", "Any mechanism"],
    ["gqa", "GQA / MQA"],
    ["mla", "DeepSeek MLA"],
    ["swa", "Sliding Window / Sinks"],
    ["qknorm", "QK-Norm / Softcap"],
    ["linear", "Linear / DeltaNet / Sparse"],
    ["mmdit", "MMDiT / 2D RoPE / Latent"],
    ["bio", "Evoformer / 3D IPA"],
  ];

  // Curated dataset of real-world models using verified public specs from official papers
  // and released HuggingFace config.json files.
  const MODELS = [
    {
      id: "amazon-ergo",
      name: "Amazon Ergo (1.1T)",
      variant: "1.1T MoE (55B active · 256E top-8+1)",
      org: "Amazon FMR",
      year: 2026,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa", "qknorm"],
      attnShort: "3:1 Hybrid Local SWA (W=512, RoPE) + Global NoPE GQA (8:1) + QK-Norm",
      tags: [["3:1 SWA/NoPE", "swa"], ["GQA 8:1", "gqa"], ["QK-Norm", ""], ["1M Context", ""]],
      layers: 64,
      dim: 8192,
      qHeads: 64,
      kvHeads: 8,
      dimHead: 128,
      pos: "RoPE (θ = 1,000,000) on 48 local SWA layers · NoPE on 16 global layers",
      ctx: "1M",
      vizId: "hybrid_swa_nope",
      docLink: "serving.md",
      kv: { type: "interleaved_swa", globalLayers: 16, localLayers: 48, window: 512, kvHeads: 8, dimHead: 128 },
      kvFormula: "16×2×8×128×N + 48×2×8×128×min(N,512) × dtype",
      why:
        "Built for 1M-token agentic coding at >400 tok/s: 48 of 64 layers cap KV cache to a tiny 512-token sliding window with RoPE (θ=1M), while every 4th layer (16 global layers) drops positional embeddings completely (NoPE) for clean 1M-token recall. Uses 8:1 GQA, per-head QK-Norm, 1 dense first block + 63 squared-ReLU MoE blocks (256 experts, top-8 + 1 shared).",
      rust: `use attention_rs::prelude::*;

// Amazon Ergo 1.1T (Amazon-FMR/Ergo): 64 layers = 48 Local SWA+RoPE + 16 Global NoPE
// Local layer (3 of every 4 layers): W = 512 sliding window + RoPE θ = 1M + QK-Norm
let local_attn = Attention::new(
    AttentionConfig::huggingface(8192, 64, 128)
        .kv_heads(8)
        .rotary_theta(1_000_000.0)
        .qk_norm(true),
    vb.pp("local_attn"),
)?;
let mut swa_cache = SlidingWindowCache::new(512)?;
let y_local = local_attn.forward_cached_sliding(&x, None, &mut swa_cache)?;

// Global layer (every 4th layer): full causal GQA with NoPE (rotary = false)
let global_attn = Attention::new(
    AttentionConfig::huggingface(8192, 64, 128)
        .kv_heads(8)
        .rotary(false)
        .qk_norm(true),
    vb.pp("global_attn"),
)?;
let mut global_cache = global_attn.new_cache(8192)?;
let y_global = global_attn.forward_cached(&x, None, &mut global_cache)?;`,
    },
    {
      id: "deepseek-v3",
      name: "DeepSeek-V3 / R1",
      variant: "671B MoE (37B active)",
      org: "DeepSeek",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["mla"],
      attnShort: "Multi-Head Latent Attention (MLA) + Decoupled YaRN RoPE",
      tags: [["MLA", "mla"], ["Decoupled RoPE", ""], ["61 layers", ""]],
      layers: 61,
      dim: 7168,
      qHeads: 128,
      kvHeads: "Latent (512 + 64)",
      dimHead: 128,
      pos: "Decoupled YaRN RoPE (θ = 10,000, rope_dim = 64)",
      ctx: "128K",
      vizId: "mla",
      docLink: "modules/mha.md",
      kv: { type: "mla", layers: 61, latentDim: 512, ropeDim: 64 },
      kvFormula: "61 × (512 + 64) × N × dtype",
      why:
        "Instead of caching full K and V across 128 heads (32,768 values/token/layer), DeepSeek-V3 projects KV into a single 512-dim compressed latent vector plus a shared 64-dim RoPE key — shrinking KV memory ~57× vs MHA and ~4.7× vs Llama 3.1 70B GQA. At decode time, W_K and W_V absorb into W_Q and W_O so the cache never even needs decompression.",
      rust: `use attention_rs::prelude::*;

// DeepSeek-V3 style Multi-Head Latent Attention (MLA) + zero-decompression MlaCache
let cfg = AttentionConfig::new(7168, 128, 128)
    .causal(true)
    .latent_q(1536)
    .latent_kv(512)
    .latent_rope_subheads(1)
    .rotary_theta(10_000.0)
    .rotary_scaling(RopeScaling::yarn(40.0, 4096));

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
let mut cache = MlaCache::new(4096); // caches only compressed c_kv (+ rope k)
let out = attn.forward_cached_mla(&x, None, &mut cache)?;`,
    },
    {
      id: "qwen3-next",
      name: "Qwen3-Next",
      variant: "80B-A3B MoE",
      org: "Alibaba Qwen",
      year: 2025,
      open: "open",
      domain: "hybrid",
      features: ["linear", "gqa", "qknorm"],
      attnShort: "3:1 Hybrid Gated DeltaNet (36L) + Full GQA with Output Gate & QK-Norm (12L)",
      tags: [["Gated DeltaNet", "hybrid"], ["GQA + QK-Norm", "gqa"], ["Output Gate", ""]],
      layers: 48,
      dim: 2048,
      qHeads: 16,
      kvHeads: "2 (on 12 GQA layers)",
      dimHead: 256,
      pos: "Partial RoPE on 12 full layers · recurrent state on 36 linear layers",
      ctx: "256K–1M",
      vizId: "gated_delta",
      docLink: "modules/frontier.md",
      kv: { type: "hybrid_delta", fullLayers: 12, kvHeads: 2, dimHead: 256, linearLayers: 36, stateHeads: 32, stateDim: 128 },
      kvFormula: "12×2×2×256×N×dtype + 36×32×128²×4B fixed state",
      why:
        "75% of layers run Gated DeltaNet — a data-dependent forget-gate + delta-rule recurrent memory with constant O(d²) state regardless of context length. Only 1 in 4 layers uses full GQA (with QK-Norm and an output gate) to anchor exact retrieval, giving tiny KV footprints even at 256K–1M tokens.",
      rust: `use attention_rs::prelude::*;

// 3 out of 4 layers: constant-memory Gated DeltaNet
let delta = GatedDeltaNet::new(GatedDeltaConfig::new(2048, 32, 128), vb.pp("linear_attn"))?;
let mut state = delta.new_cache(0)?; // fixed O(h * d^2) state
let y_lin = delta.forward_cached(&x, None, &mut state)?;

// Every 4th layer: full GQA with QK-Norm + output gate
let full = Attention::new(
    AttentionConfig::huggingface(2048, 16, 256)
        .kv_heads(2)
        .rotary_dim(64)
        .qk_norm(true)
        .output_gate(true),
    vb.pp("full_attn"),
)?;`,
    },
    {
      id: "llama-3-1-70b",
      name: "Llama 3.1 (70B)",
      variant: "Also 8B (32/8) & 405B (128/8)",
      org: "Meta",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["gqa"],
      attnShort: "Contiguous GQA (8:1) + Llama-3 Smooth-Wavelength RoPE",
      tags: [["GQA 8:1", "gqa"], ["Llama-3 RoPE", ""], ["80 layers", ""]],
      layers: 80,
      dim: 8192,
      qHeads: 64,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 500,000, Llama-3 smooth scaling ×8)",
      ctx: "128K",
      vizId: "mha",
      docLink: "serving.md",
      kv: { type: "standard", layers: 80, kvHeads: 8, dimHead: 128 },
      kvFormula: "80 × 2 × 8 × 128 × N × dtype",
      why:
        "The canonical open-weight GQA recipe: 8 query heads share each KV head (cutting KV bandwidth 8× vs MHA) paired with high-base θ = 500,000 RoPE and smooth frequency scaling across wavelengths so 8K-pretrained representations extrapolate cleanly to 128K.",
      rust: `use attention_rs::prelude::*;

// Llama 3.1 70B attention layer (exact HF contiguous GQA + Llama-3 RoPE scaling)
let cfg = AttentionConfig::huggingface(8192, 64, 128)
    .kv_heads(8)
    .rotary_theta(500_000.0)
    .rotary_scaling(RopeScaling::llama3(8.0, 8192));

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
let mut cache = attn.new_cache(8192)?; // pre-allocated in-place KvCache
let out = attn.forward_cached(&x, None, &mut cache)?;`,
    },
    {
      id: "llama-3-1-8b",
      name: "Llama 3.1 (8B)",
      variant: "Dense 8B",
      org: "Meta",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["gqa"],
      attnShort: "Contiguous GQA (4:1) + Llama-3 RoPE (θ = 500K)",
      tags: [["GQA 4:1", "gqa"], ["Llama-3 RoPE", ""], ["32 layers", ""]],
      layers: 32,
      dim: 4096,
      qHeads: 32,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 500,000, Llama-3 scaling ×8)",
      ctx: "128K",
      vizId: "mha",
      docLink: "serving.md",
      kv: { type: "standard", layers: 32, kvHeads: 8, dimHead: 128 },
      kvFormula: "32 × 2 × 8 × 128 × N × dtype",
      why:
        "Workhorse single-GPU open LLM. Uses 4:1 GQA with 8 KV heads across 32 layers — compact enough to run 128K contexts in BF16 (~16 GB KV) or ~8 GB with INT8 KV cache quantization.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(4096, 32, 128)
    .kv_heads(8)
    .rotary_theta(500_000.0)
    .rotary_scaling(RopeScaling::llama3(8.0, 8192));

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
// Optional: cut KV cache VRAM ~4x vs F32 with per-token INT8 quantization
let mut qcache = QuantizedKvCache::new(0);
let out = attn.forward_cached_quantized(&x, None, &mut qcache)?;`,
    },
    {
      id: "gemma-3-27b",
      name: "Gemma 3 (27B)",
      variant: "Also 1B / 4B / 12B",
      org: "Google DeepMind",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa", "qknorm"],
      attnShort: "5:1 Local Sliding Window (W=1024) + Global GQA + QK-Norm",
      tags: [["5:1 Local/Global", "swa"], ["GQA 2:1", "gqa"], ["QK-Norm", ""]],
      layers: 62,
      dim: 5376,
      qHeads: 32,
      kvHeads: 16,
      dimHead: 128,
      pos: "Dual RoPE: θ = 10,000 (local) & θ = 1,000,000 (global)",
      ctx: "128K",
      vizId: "local",
      docLink: "serving.md",
      kv: { type: "interleaved_swa", globalLayers: 10, localLayers: 52, window: 1024, kvHeads: 16, dimHead: 128 },
      kvFormula: "10×2×16×128×N + 52×2×16×128×min(N,1024) × dtype",
      why:
        "Upgraded from Gemma 2's 1:1 ratio to 5 local sliding-window layers (W = 1024) per 1 global layer, and replaced logit soft-capping with QK-Norm for clean FlashAttention compatibility. Caps KV growth on 84% of layers.",
      rust: `use attention_rs::prelude::*;

// Local layer (5 of every 6 layers): sliding window W = 1024 + QK-Norm
let local_attn = Attention::new(
    AttentionConfig::huggingface(5376, 32, 128)
        .kv_heads(16)
        .rotary_theta(10_000.0)
        .qk_norm(true),
    vb.pp("local_attn"),
)?;
let mut swa_cache = SlidingWindowCache::new(1024)?;
let y_local = local_attn.forward_cached_sliding(&x, None, &mut swa_cache)?;

// Global layer (every 6th layer): full context with θ = 1,000,000
let global_attn = Attention::new(
    AttentionConfig::huggingface(5376, 32, 128)
        .kv_heads(16)
        .rotary_theta(1_000_000.0)
        .qk_norm(true),
    vb.pp("global_attn"),
)?;`,
    },
    {
      id: "gpt-oss-120b",
      name: "gpt-oss (120B / 20B)",
      variant: "117B MoE (5.1B active)",
      org: "OpenAI",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa"],
      attnShort: "Alternating Local (W=128) + Global GQA + Learned Attention Sinks",
      tags: [["Attention Sinks", "swa"], ["W=128 Sliding", "swa"], ["GQA 8:1", "gqa"]],
      layers: 36,
      dim: 2880,
      qHeads: 64,
      kvHeads: 8,
      dimHead: 64,
      pos: "YaRN RoPE (θ = 150,000)",
      ctx: "128K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "interleaved_swa", globalLayers: 18, localLayers: 18, window: 128, kvHeads: 8, dimHead: 64 },
      kvFormula: "18×2×8×64×N + 18×2×8×64×min(N,128) × dtype",
      why:
        "Pairs ultra-tight 128-token alternating sliding windows with a learned per-head attention sink logit directly inside softmax (`head_learned_sink`). Queries can offload unused probability mass into the sink without polluting output values.",
      rust: `use attention_rs::prelude::*;

// gpt-oss style GQA with learned per-head attention sink + YaRN RoPE
let cfg = AttentionConfig::huggingface(2880, 64, 64)
    .kv_heads(8)
    .rotary_theta(150_000.0)
    .rotary_scaling(RopeScaling::yarn(32.0, 4096))
    .head_learned_sink(true);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
// Alternating layers use SlidingWindowCache::new(128) vs full KvCache`,
    },
    {
      id: "qwen3-32b",
      name: "Qwen3 (32B / 235B)",
      variant: "Dense 32B & MoE 235B-A22B",
      org: "Alibaba Qwen",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["gqa", "qknorm"],
      attnShort: "Contiguous GQA (8:1) + Per-Head QK-RMSNorm",
      tags: [["GQA 8:1", "gqa"], ["QK-Norm", ""], ["64 layers", ""]],
      layers: 64,
      dim: 5120,
      qHeads: 64,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 1,000,000 + YaRN)",
      ctx: "128K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 64, kvHeads: 8, dimHead: 128 },
      kvFormula: "64 × 2 × 8 × 128 × N × dtype",
      why:
        "Drops QKV biases from Qwen2.5 and adds per-head QK-Norm across all layers, preventing attention entropy collapse during long RL/reasoning post-training runs.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(5120, 64, 128)
    .kv_heads(8)
    .rotary_theta(1_000_000.0)
    .qk_norm(true)
    .qk_norm_dim_scale(true);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "llama-4-scout",
      name: "Llama 4 Scout / Maverick",
      variant: "109B MoE (17B active)",
      org: "Meta",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa", "qknorm"],
      attnShort: "iRoPE: 3:1 Chunked Local RoPE (8K) + NoPE Global GQA + QK-Norm",
      tags: [["iRoPE (NoPE)", "swa"], ["Chunked 8K", "swa"], ["QK-Norm", ""]],
      layers: 48,
      dim: 5120,
      qHeads: 40,
      kvHeads: 8,
      dimHead: 128,
      pos: "Chunked RoPE (θ = 500,000) on 36L · NoPE on 12 global layers",
      ctx: "10M (Scout)",
      vizId: "flex",
      docLink: "modules/frontier.md",
      kv: { type: "interleaved_swa", globalLayers: 12, localLayers: 36, window: 8192, kvHeads: 8, dimHead: 128 },
      kvFormula: "12×2×8×128×N + 36×2×8×128×min(N,8192) × dtype",
      why:
        "Interleaves 3 chunked local attention layers (8K non-overlapping blocks with RoPE) with 1 global layer using NO positional embeddings (NoPE) plus inference-time temperature scaling — enabling 10M-token context length extrapolation.",
      rust: `use attention_rs::prelude::*;

// Global NoPE layer (every 4th layer): causal GQA with QK-Norm and rotary disabled
let global_nope = Attention::new(
    AttentionConfig::huggingface(5120, 40, 128)
        .kv_heads(8)
        .rotary(false)
        .qk_norm(true),
    vb.pp("global_nope"),
)?;

// Local chunked layer: express exact 8K block-diagonal chunks with FlexAttention
let mask = BlockMask::from_fn(seq_len, seq_len, 64, 64, |q, k| q >= k && (q / 8192) == (k / 8192))?;`,
    },
    {
      id: "kimi-linear",
      name: "Kimi Linear (48B-A3B)",
      variant: "48B MoE (3B active)",
      org: "Moonshot AI",
      year: 2025,
      open: "open",
      domain: "hybrid",
      features: ["linear", "mla"],
      attnShort: "3:1 Hybrid Kimi Delta Attention (Gated DeltaNet) + MLA (NoPE)",
      tags: [["Delta Attention", "hybrid"], ["MLA (NoPE)", "mla"], ["1M Context", ""]],
      layers: 27,
      dim: 2304,
      qHeads: 32,
      kvHeads: "Hybrid (Delta state + MLA)",
      dimHead: 128,
      pos: "Channel-wise decay in KDA layers · NoPE in MLA layers",
      ctx: "1M",
      vizId: "gated_delta",
      docLink: "modules/frontier.md",
      kv: { type: "hybrid_mla_delta", mlaLayers: 7, latentDim: 512, linearLayers: 20, stateHeads: 32, stateDim: 128 },
      kvFormula: "7×512×N×dtype + 20×32×128²×4B fixed state",
      why:
        "Combines both modern KV-compression breakthroughs in one architecture: 75% constant-memory delta-rule linear layers paired with 25% NoPE Multi-Latent Attention layers, cutting 1M-context KV memory by >75% while matching full attention.",
      rust: `use attention_rs::prelude::*;

// 3/4 layers: Gated DeltaNet associative memory (O(d^2) constant state)
let kda = GatedDeltaNet::new(GatedDeltaConfig::new(2304, 32, 128), vb.pp("kda"))?;

// 1/4 layers: NoPE Multi-Latent Attention with compressed MlaCache
let mla = Attention::new(
    AttentionConfig::new(2304, 32, 128).causal(true).latent_kv(512),
    vb.pp("mla"),
)?;`,
    },
    {
      id: "gemma-2-27b",
      name: "Gemma 2 (27B)",
      variant: "Also 2B & 9B",
      org: "Google DeepMind",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa", "qknorm"],
      attnShort: "Alternating Local (W=4096) + Global GQA + Logit Soft-Cap (50.0)",
      tags: [["Logit Softcap 50", ""], ["1:1 Sliding 4K", "swa"], ["GQA 2:1", "gqa"]],
      layers: 46,
      dim: 4608,
      qHeads: 32,
      kvHeads: 16,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 10,000)",
      ctx: "8K",
      vizId: "flex",
      docLink: "modules/mha.md",
      kv: { type: "interleaved_swa", globalLayers: 23, localLayers: 23, window: 4096, kvHeads: 16, dimHead: 128 },
      kvFormula: "23×2×16×128×N + 23×2×16×128×min(N,4096) × dtype",
      why:
        "Popularized tanh attention logit soft-capping (`50 * tanh(sim / 50)`) to keep attention scores well-conditioned without QK-Norm, paired with alternating 4K local and global GQA layers.",
      rust: `use attention_rs::prelude::*;

// Gemma 2 style GQA with logit soft-clamping at 50.0
let cfg = AttentionConfig::huggingface(4608, 32, 128)
    .kv_heads(16)
    .logit_softclamp(50.0);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
// Or compose SoftcapMod::new(50.0) inside flex_attention with BlockMask::sliding_window!`,
    },
    {
      id: "mistral-7b",
      name: "Mistral 7B / Mixtral 8x7B",
      variant: "7B Dense & 47B MoE",
      org: "Mistral AI",
      year: 2023,
      open: "open",
      domain: "llm",
      features: ["swa", "gqa"],
      attnShort: "Contiguous GQA (4:1) + Sliding Window Attention (W=4096)",
      tags: [["Sliding W=4096", "swa"], ["GQA 4:1", "gqa"], ["32 layers", ""]],
      layers: 32,
      dim: 4096,
      qHeads: 32,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 10K Mistral v0.1 / 1M Mixtral)",
      ctx: "32K",
      vizId: "local",
      docLink: "serving.md",
      kv: { type: "swa_all", layers: 32, window: 4096, kvHeads: 8, dimHead: 128 },
      kvFormula: "32 × 2 × 8 × 128 × min(N, 4096) × dtype",
      why:
        "Demonstrated that rolling-buffer sliding-window attention (W=4096 across 32 layers gives a 131K theoretical receptive field) combined with 4:1 GQA caps KV cache size at a strict constant ceiling past 4K tokens.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(4096, 32, 128)
    .kv_heads(8)
    .rotary_theta(10_000.0);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;
// Fixed-size rolling KV ring buffer (caps VRAM past 4096 tokens):
let mut cache = SlidingWindowCache::new(4096)?;
let out = attn.forward_cached_sliding(&x, None, &mut cache)?;`,
    },
    {
      id: "qwen2-5-72b",
      name: "Qwen2.5 (72B / 7B)",
      variant: "0.5B to 72B Dense",
      org: "Alibaba Qwen",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["gqa"],
      attnShort: "Contiguous GQA (8:1) + High-Base RoPE (θ = 1M) + YaRN",
      tags: [["GQA 8:1", "gqa"], ["RoPE θ=1M", ""], ["80 layers", ""]],
      layers: 80,
      dim: 8192,
      qHeads: 64,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 1,000,000 + YaRN)",
      ctx: "128K",
      vizId: "mha",
      docLink: "serving.md",
      kv: { type: "standard", layers: 80, kvHeads: 8, dimHead: 128 },
      kvFormula: "80 × 2 × 8 × 128 × N × dtype",
      why:
        "Uses ABF (Adjusted Base Frequency) RoPE with θ = 1,000,000 natively and YaRN scaling for 128K contexts, paired with 8:1 GQA across 80 layers.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(8192, 64, 128)
    .kv_heads(8)
    .rotary_theta(1_000_000.0)
    .rotary_scaling(RopeScaling::yarn(4.0, 32768));

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "deepseek-nsa",
      name: "DeepSeek NSA",
      variant: "Native Sparse Attention (27B)",
      org: "DeepSeek",
      year: 2025,
      open: "paper",
      domain: "hybrid",
      features: ["linear", "gqa", "swa"],
      attnShort: "3-Branch Hardware-Aligned Sparse Attention (Compress + Top-k Select + Window)",
      tags: [["Native Sparse", "hybrid"], ["3-Branch Gate", ""], ["GQA-Shared", "gqa"]],
      layers: 30,
      dim: 2560,
      qHeads: 64,
      kvHeads: 4,
      dimHead: 128,
      pos: "RoPE (64K native training)",
      ctx: "64K+",
      vizId: "nsa",
      docLink: "modules/sparse.md",
      kv: { type: "standard", layers: 30, kvHeads: 4, dimHead: 128 },
      kvFormula: "30 × 2 × 4 × 128 × N × dtype (computes on ~10% of blocks)",
      why:
        "Instead of post-hoc KV eviction, NSA trains end-to-end with three parallel branches — coarse compressed blocks, fine top-k selected blocks (shared across GQA head groups for Tensor Core efficiency), and a local sliding window — merged by a learned per-head gate.",
      rust: `use attention_rs::prelude::*;

// DeepSeek Native Sparse Attention (compressed + selected + sliding branches)
let mut cfg = nsa::NsaConfig::new(
    2560, 128, 64,   // dim, dim_head, heads
    512,             // sliding_window_size
    32, 16,          // compress_block_size, compress_stride
    64, 16,          // selection_block_size, num_selected_blocks
);
cfg.kv_heads = Some(4);
cfg.causal = true;

let attn = nsa::SparseAttention::new(cfg, vb.pp("nsa"))?;
let out = attn.forward(&x, None)?;`,
    },
    {
      id: "diff-transformer",
      name: "Diff Transformer",
      variant: "3B–13B Research LLM",
      org: "Microsoft Research",
      year: 2024,
      open: "open",
      domain: "hybrid",
      features: ["linear", "gqa"],
      attnShort: "Differential Attention (Dual-Softmax Noise Cancellation)",
      tags: [["Diff Attn", "hybrid"], ["Noise Cancelling", ""], ["Per-Head RMSNorm", ""]],
      layers: 28,
      dim: 3072,
      qHeads: 12,
      kvHeads: 12,
      dimHead: 128,
      pos: "RoPE",
      ctx: "64K",
      vizId: "diff_attn",
      docLink: "modules/frontier.md",
      kv: { type: "standard", layers: 28, kvHeads: 12, dimHead: 256 },
      kvFormula: "28 × 2 × 12 × 256 × N × dtype",
      why:
        "Standard softmax assigns non-zero weight to irrelevant context tokens ('attention noise'). Differential Attention computes two separate softmax maps and subtracts them (softmax₁ − λ·softmax₂), acting like a differential amplifier that zeroes out common-mode noise.",
      rust: `use attention_rs::prelude::*;

// Microsoft Differential Attention with GQA, RoPE, and incremental KvCache
let cfg = DiffAttentionConfig::new(3072, 12, 128)
    .kv_heads(4)
    .causal(true)
    .rotary(true)
    .layer_idx(layer_idx);

let diff = DifferentialAttention::new(cfg, vb.pp("diff_attn"))?;
let mut cache = diff.new_cache(4096)?;
let out = diff.forward_cached(&x, None, &mut cache)?;`,
    },
    {
      id: "olmo-2-32b",
      name: "OLMo 2 (32B)",
      variant: "Also 7B & 13B (Fully Open)",
      org: "AllenAI (AI2)",
      year: 2025,
      open: "open",
      domain: "llm",
      features: ["gqa", "qknorm"],
      attnShort: "Contiguous GQA (5:1) + Per-Head QK-Norm",
      tags: [["Fully Open", ""], ["GQA 5:1", "gqa"], ["QK-Norm", ""]],
      layers: 64,
      dim: 5120,
      qHeads: 40,
      kvHeads: 8,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 500,000)",
      ctx: "32K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 64, kvHeads: 8, dimHead: 128 },
      kvFormula: "64 × 2 × 8 × 128 × N × dtype",
      why:
        "Fully open weights, training data, and logs. AI2's ablations proved that combining RMSNorm on Q and K with RMSNorm after attention/MLP eliminates training loss spikes completely.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(5120, 40, 128)
    .kv_heads(8)
    .rotary_theta(500_000.0)
    .qk_norm(true);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "phi-4-14b",
      name: "Phi-4 (14B)",
      variant: "Dense 14B",
      org: "Microsoft",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["gqa"],
      attnShort: "Contiguous GQA (4:1) + High-Base RoPE (θ = 250K)",
      tags: [["GQA 4:1", "gqa"], ["RoPE θ=250K", ""], ["40 layers", ""]],
      layers: 40,
      dim: 5120,
      qHeads: 40,
      kvHeads: 10,
      dimHead: 128,
      pos: "Half-split RoPE (θ = 250,000)",
      ctx: "16K",
      vizId: "mha",
      docLink: "serving.md",
      kv: { type: "standard", layers: 40, kvHeads: 10, dimHead: 128 },
      kvFormula: "40 × 2 × 10 × 128 × N × dtype",
      why:
        "Clean, textbook dense GQA transformer (40 Q heads, 10 KV heads) showing that standard GQA + synthetic data quality achieves frontier reasoning in 14B parameters.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(5120, 40, 128)
    .kv_heads(10)
    .rotary_theta(250_000.0);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "command-r-plus",
      name: "Command R+ (104B)",
      variant: "104B Enterprise RAG LLM",
      org: "Cohere",
      year: 2024,
      open: "open",
      domain: "llm",
      features: ["gqa", "qknorm"],
      attnShort: "Aggressive GQA (12:1) + QK-Norm + Ultra-High-Base RoPE (θ = 4M)",
      tags: [["GQA 12:1", "gqa"], ["QK-Norm", ""], ["RoPE θ=4M", ""]],
      layers: 64,
      dim: 12288,
      qHeads: 96,
      kvHeads: 8,
      dimHead: 128,
      pos: "RoPE (θ = 4,000,000)",
      ctx: "128K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 64, kvHeads: 8, dimHead: 128 },
      kvFormula: "64 × 2 × 8 × 128 × N × dtype",
      why:
        "Despite 12,288 hidden dim and 96 query heads, uses just 8 KV heads (12:1 GQA) so its 128K RAG KV cache stays identical in size to a 32B model.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::huggingface(12288, 96, 128)
    .kv_heads(8)
    .rotary_theta(4_000_000.0)
    .qk_norm(true);

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "starcoder",
      name: "StarCoder (15.5B)",
      variant: "Code LLM (also Falcon 40B)",
      org: "BigCode",
      year: 2023,
      open: "open",
      domain: "llm",
      features: ["gqa"],
      attnShort: "Multi-Query Attention (MQA — single shared KV head)",
      tags: [["MQA (48:1)", "gqa"], ["40 layers", ""], ["Code", ""]],
      layers: 40,
      dim: 6144,
      qHeads: 48,
      kvHeads: 1,
      dimHead: 128,
      pos: "Learned absolute embeddings",
      ctx: "8K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 40, kvHeads: 1, dimHead: 128 },
      kvFormula: "40 × 2 × 1 × 128 × N × dtype",
      why:
        "All 48 query heads share a single K/V head, cutting KV cache traffic 48× compared to MHA for low-latency IDE code completion before GQA became the standard sweet spot.",
      rust: `use attention_rs::prelude::*;

// Multi-Query Attention (kv_heads = 1)
let cfg = AttentionConfig::new(6144, 48, 128)
    .causal(true)
    .kv_heads(1);

let attn = Attention::new(cfg, vb.pp("attn"))?;`,
    },
    {
      id: "mpt-30b",
      name: "BLOOM / MPT-30B",
      variant: "MPT-30B (also BLOOM 176B)",
      org: "MosaicML / BigScience",
      year: 2023,
      open: "open",
      domain: "llm",
      features: [],
      attnShort: "Causal MHA + ALiBi (Attention with Linear Biases)",
      tags: [["ALiBi", ""], ["MHA 1:1", ""], ["No Pos Embeds", ""]],
      layers: 48,
      dim: 7168,
      qHeads: 64,
      kvHeads: 64,
      dimHead: 112,
      pos: "ALiBi (fixed per-head distance slopes, zero learned params)",
      ctx: "8K+",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 48, kvHeads: 64, dimHead: 112 },
      kvFormula: "48 × 2 × 64 × 112 × N × dtype",
      why:
        "Before high-base RoPE / YaRN matured, ALiBi enabled zero-shot length extrapolation by subtracting a fixed head-specific slope times token distance directly from attention logits.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::new(7168, 64, 112)
    .causal(true)
    .alibi(true);

let attn = Attention::new(cfg, vb.pp("attn"))?;
// Or compose AlibiMod::new(64) directly inside flex_attention!`,
    },
    {
      id: "t5-xxl",
      name: "T5 / Flan-T5 (XXL 11B)",
      variant: "Encoder-Decoder 11B",
      org: "Google",
      year: 2020,
      open: "open",
      domain: "llm",
      features: [],
      attnShort: "MHA + Logarithmic Bucketed Relative Position Bias",
      tags: [["T5 RelPos Bias", ""], ["Enc-Dec", ""], ["64 heads", ""]],
      layers: 24,
      dim: 4096,
      qHeads: 64,
      kvHeads: 64,
      dimHead: 64,
      pos: "T5 32-bucket relative bias (max distance 128)",
      ctx: "512–4K",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 24, kvHeads: 64, dimHead: 64 },
      kvFormula: "24 × 2 × 64 × 64 × N × dtype (decoder self-attn)",
      why:
        "Replaced sinusoidal embeddings with learned scalar biases indexed by logarithmically bucketed relative distances, shared across layers.",
      rust: `use attention_rs::prelude::*;

let cfg = AttentionConfig::new(4096, 64, 64)
    .causal(true) // false for encoder
    .rel_pos(RelPosBias::T5 { num_buckets: 32, max_distance: 128 });

let attn = Attention::new(cfg, vb.pp("self_attn"))?;`,
    },
    {
      id: "gpt-3-175b",
      name: "GPT-3 (175B)",
      variant: "Classic MHA Baseline (also GPT-2)",
      org: "OpenAI",
      year: 2020,
      open: "paper",
      domain: "llm",
      features: [],
      attnShort: "Classic Causal MHA (1:1 Q/KV) + Alternating Locally Banded Sparse",
      tags: [["Classic MHA", ""], ["96 KV heads", ""], ["Baseline", ""]],
      layers: 96,
      dim: 12288,
      qHeads: 96,
      kvHeads: 96,
      dimHead: 128,
      pos: "Learned absolute positional embeddings",
      ctx: "2K (shown scaled in simulator)",
      vizId: "mha",
      docLink: "modules/mha.md",
      kv: { type: "standard", layers: 96, kvHeads: 96, dimHead: 128 },
      kvFormula: "96 × 2 × 96 × 128 × N × dtype",
      why:
        "The historical anchor for understanding modern attention: with 96 ungrouped KV heads across 96 layers, scaling classic MHA to 128K tokens would require ~604 GB of BF16 KV cache for a *single* request — explaining why MQA, GQA, Sliding Window, MLA, and Hybrid DeltaNet were invented.",
      rust: `use attention_rs::prelude::*;

// Classic Vaswani / GPT-style Multi-Head Attention
let cfg = AttentionConfig::new(12288, 96, 128).causal(true);
let attn = Attention::new(cfg, vb.pp("attn"))?;`,
    },
    {
      id: "infini-transformer",
      name: "Infini-Transformer",
      variant: "1B–8B Streaming Context",
      org: "Google",
      year: 2024,
      open: "paper",
      domain: "hybrid",
      features: ["linear", "swa"],
      attnShort: "Segment-Local Exact Attention + Delta-Rule Compressive Memory",
      tags: [["Compressive Mem", "hybrid"], ["Delta Rule", "hybrid"], ["Bounded RAM", ""]],
      layers: 32,
      dim: 4096,
      qHeads: 32,
      kvHeads: 32,
      dimHead: 128,
      pos: "Segment-local RoPE + persistent associative memory matrix",
      ctx: "1M+ (streaming)",
      vizId: "infini",
      docLink: "modules/recurrence.md",
      kv: { type: "infini", layers: 32, heads: 32, dimHead: 128, segLen: 2048 },
      kvFormula: "32×2×32×128×min(N,2048)×dtype + 32×32×128²×4B memory",
      why:
        "Processes arbitrarily long streams in fixed memory: each 2K segment runs exact causal dot-product attention while older K/V pairs are folded into a per-head compressive matrix via the delta rule and blended with a learned gate β.",
      rust: `use attention_rs::prelude::*;

// Segment-local attention + compressive delta-rule memory
let attn = InfiniAttention::new(4096, 32, 128, true, false, vb.pp("infini"))?;
let (out_seg1, mem) = attn.forward_segment(&seg1, None)?;
let (out_seg2, _mem2) = attn.forward_segment(&seg2, Some(&mem))?;`,
    },
    {
      id: "flux-sd3",
      name: "FLUX.1 / Stable Diffusion 3",
      variant: "FLUX.1 12B · SD3 8B",
      org: "Black Forest Labs / Stability AI",
      year: 2024,
      open: "open",
      domain: "multimodal",
      features: ["mmdit", "qknorm"],
      attnShort: "MMDiT Dual-Stream Joint Attention + QK-RMSNorm + 2D Axial RoPE",
      tags: [["MMDiT Dual-Stream", "mmdit"], ["2D RoPE", "mmdit"], ["QK-Norm", ""]],
      layers: 19,
      dim: 3072,
      qHeads: 24,
      kvHeads: 24,
      dimHead: 128,
      pos: "2D Axial RoPE on image patch grid + 1D on text tokens",
      ctx: "Image patches + Text",
      vizId: "mmdit",
      docLink: "modules/frontier.md",
      kv: null,
      kvFormula: "Bidirectional diffusion — O((N_img + N_txt)²), no autoregressive KV cache",
      why:
        "Text and image tokens keep separate Q/K/V and output projections (respecting distinct modality statistics) but concatenate inside a single joint softmax attention matrix with QK-RMSNorm and 2D spatial RoPE, producing dramatically stronger typography and prompt adherence.",
      rust: `use attention_rs::prelude::*;

// FLUX.1 / SD3 dual-stream MMDiT attention with per-stream QK-Norm & 2D RoPE
let cfg = MmDitConfig::new(3072, 3072, 24, 128)
    .qk_norm(true)
    .rotary_2d_dim(128);

let mmdit = MmDitAttention::new(cfg, vb.pp("double_block"))?;
let (out_text, out_img) = mmdit.forward(&text, &img_patches, None, None, Some((64, 64)))?;`,
    },
    {
      id: "perceiver-io",
      name: "Perceiver / Perceiver IO",
      variant: "Multimodal Byte/Pixel Transformer",
      org: "Google DeepMind",
      year: 2021,
      open: "open",
      domain: "multimodal",
      features: ["mmdit"],
      attnShort: "Asymmetric Latent Cross-Attention + Latent Self-Attention",
      tags: [["Latent Bottleneck", "mmdit"], ["O(N·M + L·M²)", ""], ["Modality-Agnostic", ""]],
      layers: 48,
      dim: 1280,
      qHeads: 8,
      kvHeads: 8,
      dimHead: 160,
      pos: "Fourier positional features on inputs",
      ctx: "100K+ raw pixels/audio → 512 latents",
      vizId: "perceiver",
      docLink: "modules/latent.md",
      kv: null,
      kvFormula: "Cross-attends N raw inputs into M ≪ N latents; deep stack runs in O(M²)",
      why:
        "Decouples network depth from raw input size by cross-attending a small learned latent array (e.g. 512 tokens) to huge raw pixel/audio/point-cloud inputs, then running deep self-attention purely on the compact latents.",
      rust: `use attention_rs::prelude::*;

// Cross-attend M latents over N multimodal input tokens
let cross = perceiver::PerceiverAttention::new(1280, Some(261), 8, 160, false, true, vb.pp("cross"))?;
let latents = cross.forward_with_context(&latents, Some(&raw_inputs), None, None)?;

// Deep self-attention purely in latent space
let self_attn = perceiver::PerceiverAttention::new(1280, None, 8, 160, false, true, vb.pp("self"))?;
let latents = self_attn.forward(&latents, None)?;`,
    },
    {
      id: "segformer",
      name: "SegFormer (MiT-B5)",
      variant: "Semantic Segmentation ViT",
      org: "NVIDIA",
      year: 2021,
      open: "open",
      domain: "vision",
      features: ["mmdit"],
      attnShort: "Spatial-Reduction Efficient Self-Attention (Strided Conv KV)",
      tags: [["Spatial Reduction", "mmdit"], ["O(N² / R²)", ""], ["No Pos Enc", ""]],
      layers: 36,
      dim: 512,
      qHeads: 8,
      kvHeads: 8,
      dimHead: 64,
      pos: "None (uses Mix-FFN 3×3 depthwise conv)",
      ctx: "Multi-scale 2D feature maps",
      vizId: "segformer",
      docLink: "modules/vision.md",
      kv: null,
      kvFormula: "Strided conv reduces K/V spatial tokens by R² (64× at stage 1)",
      why:
        "High-resolution segmentation maps have tens of thousands of spatial tokens; compressing K and V with a stride-R convolution cuts attention FLOPs up to 64× while keeping full-resolution queries.",
      rust: `use attention_rs::prelude::*;

// Stage-1 SegFormer attention: 8x spatial reduction (64x fewer KV tokens)
let attn = segformer::EfficientSelfAttention::new(64, 1, 8, vb.pp("attn"))?;
let out = attn.forward(&feature_map_bchw)?;`,
    },
    {
      id: "timesformer",
      name: "TimeSformer",
      variant: "Video Understanding Transformer",
      org: "Meta AI",
      year: 2021,
      open: "open",
      domain: "vision",
      features: ["mmdit"],
      attnShort: "Divided Space-Time Attention (Factorized Temporal + Spatial)",
      tags: [["Space-Time Split", "mmdit"], ["Video", ""], ["CLS Token", ""]],
      layers: 12,
      dim: 768,
      qHeads: 12,
      kvHeads: 12,
      dimHead: 64,
      pos: "Separable learned spatial + temporal embeddings",
      ctx: "T frames × H × W patches",
      vizId: "timesformer",
      docLink: "modules/vision.md",
      kv: null,
      kvFormula: "Factorizes O((T·H·W)²) into O(T·H·W·(T + H·W))",
      why:
        "Joint attention across every patch in every video frame explodes quadratically. Factorizing each block into temporal attention (same patch across frames) followed by spatial attention (within each frame) preserves accuracy at a fraction of the compute.",
      rust: `use attention_rs::prelude::*;

let time_attn = timesformer::DividedSpaceTimeAttention::new(768, 12, 64, vb.pp("time"))?;
let space_attn = timesformer::DividedSpaceTimeAttention::new(768, 12, 64, vb.pp("space"))?;
// Apply over (batch, frames, patches, dim) + CLS token`,
    },
    {
      id: "alphafold2",
      name: "AlphaFold2",
      variant: "Evoformer (48L) + Structure Module (8L IPA)",
      org: "Google DeepMind",
      year: 2021,
      open: "open",
      domain: "bio",
      features: ["bio"],
      attnShort: "Evoformer (Row/Col MSA + Triangle Attn) + SE(3) Invariant Point Attention",
      tags: [["Evoformer", "bio"], ["Triangle Attn", "bio"], ["3D IPA", "bio"]],
      layers: 56,
      dim: 256,
      qHeads: 8,
      kvHeads: 8,
      dimHead: 32,
      pos: "Pairwise residue-residue representation + 3D rigid backbone frames",
      ctx: "MSA sequences × L residues",
      vizId: "evoformer",
      docLink: "modules/alphafold.md",
      kv: null,
      kvFormula: "Pair triangle updates O(L³); 3D IPA attends over scalar + 3D Euclidean points + pair bias",
      why:
        "Attention isn't just for text: AlphaFold2's Evoformer injects pairwise distance/triangle constraints directly into row/column attention logits, then hands off to Invariant Point Attention (IPA), whose logits stay strictly invariant under any 3D rigid rotation and translation.",
      rust: `use attention_rs::prelude::*;

// Evoformer block (MSA row/col + outer product mean + triangle mult + triangle attn)
let evo = EvoformerBlock::new(256, 8, 32, false, vb.pp("evoformer"))?;

// Structure module: SE(3)-equivariant Invariant Point Attention transformer
let ipa = IpaTransformer::new(IpaConfig::new(384), 8, false, vb.pp("ipa"))?;`,
    },
  ];

  // Context length stops for the live interactive KV Cache Simulator
  const CTX_STOPS = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576];
  const CTX_LABELS = ["4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"];

  function computeKvBytes(model, ctx, bytesPerElem) {
    const k = model.kv;
    if (!k) return null;
    switch (k.type) {
      case "standard":
        return k.layers * 2 * k.kvHeads * k.dimHead * ctx * bytesPerElem;
      case "swa_all":
        return k.layers * 2 * k.kvHeads * k.dimHead * Math.min(ctx, k.window) * bytesPerElem;
      case "interleaved_swa":
        return (
          (k.globalLayers * ctx + k.localLayers * Math.min(ctx, k.window)) *
          2 *
          k.kvHeads *
          k.dimHead *
          bytesPerElem
        );
      case "mla":
        return k.layers * (k.latentDim + k.ropeDim) * ctx * bytesPerElem;
      case "hybrid_delta": {
        const kvPart = k.fullLayers * 2 * k.kvHeads * k.dimHead * ctx * bytesPerElem;
        const statePart = k.linearLayers * k.stateHeads * k.stateDim * k.stateDim * 4; // F32 recurrent state
        return kvPart + statePart;
      }
      case "hybrid_mla_delta": {
        const mlaPart = k.mlaLayers * k.latentDim * ctx * bytesPerElem;
        const statePart = k.linearLayers * k.stateHeads * k.stateDim * k.stateDim * 4;
        return mlaPart + statePart;
      }
      case "infini": {
        const localPart = k.layers * 2 * k.heads * k.dimHead * Math.min(ctx, k.segLen) * bytesPerElem;
        const memPart = k.layers * k.heads * k.dimHead * k.dimHead * 4;
        return localPart + memPart;
      }
      default:
        return null;
    }
  }

  function fmtBytes(b) {
    if (b == null) return "N/A";
    if (b >= 1e9) return (b / 1e9).toFixed(b >= 100e9 ? 0 : b >= 10e9 ? 1 : 2) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(b >= 100e6 ? 0 : 1) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
    return b + " B";
  }

  function barColor(bytes, ctx) {
    // Visual severity relative to a single 80GB GPU at 128K (scaled by ctx/128K)
    const gb = bytes / 1e9;
    const scale = Math.max(ctx / 131072, 0.25);
    const norm = gb / scale;
    if (norm <= 10) return "var(--ma-teal)";
    if (norm <= 30) return "var(--ma-blue)";
    if (norm <= 80) return "var(--ma-amber)";
    return "var(--ma-orange)";
  }

  function h(tag, attrs, ...children) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null || v === false) continue;
        if (k === "class") el.className = v;
        else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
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

  function vizHref(vizId) {
    const isOffline = window.location.protocol === "file:" || window.location.pathname.endsWith("offline.html");
    if (isOffline) return "../attention-viz/offline.html?m=" + encodeURIComponent(vizId);
    return "../visualizer/?m=" + encodeURIComponent(vizId);
  }

  function docHref(mdPath) {
    const isOffline = window.location.protocol === "file:" || window.location.pathname.endsWith("offline.html");
    if (isOffline) return "https://anas-rz.github.io/attention-rs/" + mdPath.replace(/\.md$/, "/");
    return "../" + mdPath.replace(/\.md$/, "/");
  }

  function copyText(text, btn) {
    const orig = btn.textContent;
    const done = () => {
      btn.textContent = "✓ Copied!";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, done) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      done();
    } catch (_) {}
    document.body.removeChild(ta);
  }

  class ModelAtlas {
    constructor(root) {
      this.root = root;
      this.byId = Object.fromEntries(MODELS.map((m) => [m.id, m]));
      const fromUrl = new URLSearchParams(window.location.search).get("model");
      this.state = {
        mode: "explore", // "explore" | "compare" | "kv"
        domain: "all",
        feature: "all",
        openOnly: false,
        q: "",
        sort: "year", // "year" | "kv_asc" | "kv_desc" | "name"
        ctxIdx: 5, // 128K default
        bytes: 2, // BF16 / FP16
        selected: this.byId[fromUrl] ? fromUrl : "amazon-ergo",
        cmpA: "amazon-ergo",
        cmpB: "deepseek-v3",
      };
      this.render();
    }

    ctx() {
      return CTX_STOPS[this.state.ctxIdx];
    }

    ctxLabel() {
      return CTX_LABELS[this.state.ctxIdx];
    }

    dtypeLabel() {
      return { 2: "BF16 / FP16", 1: "INT8", 4: "FP32" }[this.state.bytes];
    }

    filtered() {
      const s = this.state;
      const list = MODELS.filter((m) => {
        if (s.domain !== "all" && m.domain !== s.domain) return false;
        if (s.feature !== "all" && !m.features.includes(s.feature)) return false;
        if (s.openOnly && m.open !== "open") return false;
        if (s.q) {
          const hay = [
            m.name,
            m.variant,
            m.org,
            m.attnShort,
            m.pos,
            m.why,
            ...(m.tags || []).map((t) => t[0]),
          ]
            .join(" ")
            .toLowerCase();
          if (!s.q.split(/\s+/).every((w) => hay.includes(w))) return false;
        }
        return true;
      });
      const ctx = this.ctx();
      const b = s.bytes;
      return list.sort((a, z) => {
        if (s.sort === "name") return a.name.localeCompare(z.name);
        if (s.sort === "kv_asc" || s.sort === "kv_desc") {
          const ka = computeKvBytes(a, ctx, b);
          const kz = computeKvBytes(z, ctx, b);
          if (ka == null && kz == null) return z.year - a.year;
          if (ka == null) return 1;
          if (kz == null) return -1;
          return s.sort === "kv_asc" ? ka - kz : kz - ka;
        }
        return z.year - a.year || a.name.localeCompare(z.name);
      });
    }

    render() {
      this.root.innerHTML = "";
      this.root.classList.add("ma");

      // Hero stats strip (dynamically reflects selected context length!)
      const ctx = this.ctx();
      const b = this.state.bytes;
      const mlaKv = computeKvBytes(this.byId["deepseek-v3"], ctx, b);
      const llamaKv = computeKvBytes(this.byId["llama-3-1-70b"], ctx, b);
      const gpt3Kv = computeKvBytes(this.byId["gpt-3-175b"], ctx, b);
      const openCount = MODELS.filter((m) => m.open === "open").length;

      const heroStrip = h(
        "div",
        { class: "ma-hero-strip" },
        h("div", { class: "ma-stat" }, h("strong", {}, `${MODELS.length} models`), h("span", {}, `${openCount} open-weight · ${MODELS.length - openCount} paper/disclosed`)),
        h("div", { class: "ma-stat" }, h("strong", {}, fmtBytes(mlaKv)), h("span", {}, `DeepSeek-V3 671B MLA KV @ ${this.ctxLabel()} (${this.dtypeLabel()})`)),
        h("div", { class: "ma-stat" }, h("strong", {}, `${(llamaKv / mlaKv).toFixed(1)}× smaller`), h("span", {}, `MLA vs. Llama 3.1 70B GQA (${fmtBytes(llamaKv)})`)),
        h("div", { class: "ma-stat" }, h("strong", {}, `${Math.round(gpt3Kv / mlaKv)}× smaller`), h("span", {}, `MLA vs. classic GPT-3 175B MHA (${fmtBytes(gpt3Kv)})`)),
      );

      // Live KV Cache Simulator bar
      const ctxOut = h("output", {}, this.ctxLabel());
      const ctxSlider = h("input", {
        type: "range",
        min: 0,
        max: CTX_STOPS.length - 1,
        step: 1,
        value: this.state.ctxIdx,
        "aria-label": "Simulated context length",
        oninput: (e) => {
          this.state.ctxIdx = parseInt(e.target.value, 10);
          ctxOut.textContent = this.ctxLabel();
          this.render();
        },
      });
      const dtypeSel = h(
        "select",
        {
          class: "ma-select",
          "aria-label": "KV cache precision",
          onchange: (e) => {
            this.state.bytes = parseInt(e.target.value, 10);
            this.render();
          },
        },
        [
          [2, "BF16 / FP16 (2 B)"],
          [1, "INT8 KV Cache (1 B)"],
          [4, "FP32 (4 B)"],
        ].map(([val, label]) => h("option", { value: val, selected: this.state.bytes === val }, label)),
      );

      const sim = h(
        "div",
        { class: "ma-sim" },
        h(
          "div",
          { class: "ma-sim-row" },
          h("span", { class: "ma-sim-title" }, "⚡ Live KV-Cache Simulator (1 request)"),
          h("label", { class: "ma-sim-ctrl" }, "Context length:", ctxSlider, ctxOut),
          h("label", { class: "ma-sim-ctrl" }, "KV precision:", dtypeSel),
        ),
        h(
          "p",
          { class: "ma-sim-note" },
          "Drag the context slider to watch why modern open models moved from MHA → GQA → Sliding Windows → DeepSeek MLA & Hybrid Gated DeltaNet. Every card, ranking bar, and side-by-side diff updates live.",
        ),
      );

      // Mode switcher
      const modeBar = h(
        "div",
        { class: "ma-modebar", role: "tablist" },
        [
          ["explore", "🧭 Explore & Inspect"],
          ["compare", "⚖️ Compare Two Models"],
          ["kv", "📊 KV Cache Leaderboard"],
        ].map(([k, label]) =>
          h(
            "button",
            {
              type: "button",
              class: "ma-tab",
              "aria-selected": String(this.state.mode === k),
              onclick: () => {
                this.state.mode = k;
                this.render();
              },
            },
            label,
          ),
        ),
      );

      this.root.append(heroStrip, sim, modeBar);

      if (this.state.mode === "explore") this.renderExplore();
      else if (this.state.mode === "compare") this.renderCompare();
      else this.renderKvLeaderboard();

      this.renderFullTable();
    }

    renderExplore() {
      const list = this.filtered();
      const ctx = this.ctx();
      const b = this.state.bytes;

      const search = h("input", {
        type: "search",
        class: "ma-search",
        value: this.state.q,
        placeholder: "Search models, labs, or tricks (e.g. 'DeepSeek', 'sink', 'DeltaNet', 'QK-Norm', 'RoPE')…",
        "aria-label": "Search models",
        oninput: (e) => {
          this.state.q = e.target.value.toLowerCase();
          this.updateExploreBody();
        },
      });

      const sortSel = h(
        "select",
        {
          class: "ma-select",
          "aria-label": "Sort models",
          onchange: (e) => {
            this.state.sort = e.target.value;
            this.updateExploreBody();
          },
        },
        [
          ["year", "Sort: Newest first"],
          ["kv_asc", "Sort: Smallest KV cache"],
          ["kv_desc", "Sort: Largest KV cache"],
          ["name", "Sort: Name (A–Z)"],
        ].map(([v, label]) => h("option", { value: v, selected: this.state.sort === v }, label)),
      );

      const openToggle = h(
        "button",
        {
          type: "button",
          class: "ma-chip",
          "aria-pressed": String(this.state.openOnly),
          onclick: () => {
            this.state.openOnly = !this.state.openOnly;
            this.render();
          },
        },
        "Open weights only",
      );

      this.countEl = h("span", { class: "ma-count" }, `${list.length} of ${MODELS.length} models`);

      const domainChips = h(
        "div",
        { class: "ma-filter-group" },
        h("span", { class: "ma-filter-label" }, "Domain:"),
        DOMAINS.map(([k, label]) =>
          h(
            "button",
            {
              type: "button",
              class: "ma-chip",
              "aria-pressed": String(this.state.domain === k),
              onclick: () => {
                this.state.domain = k;
                this.render();
              },
            },
            label,
          ),
        ),
      );

      const featChips = h(
        "div",
        { class: "ma-filter-group" },
        h("span", { class: "ma-filter-label" }, "Mechanism:"),
        FEATURES.map(([k, label]) =>
          h(
            "button",
            {
              type: "button",
              class: "ma-chip",
              "aria-pressed": String(this.state.feature === k),
              onclick: () => {
                this.state.feature = k;
                this.render();
              },
            },
            label,
          ),
        ),
      );

      this.gridHost = h("div");
      this.inspectorHost = h("div");

      this.root.append(
        h("div", { class: "ma-toolbar" }, search, sortSel, openToggle, this.countEl),
        domainChips,
        featChips,
        this.inspectorHost,
        this.gridHost,
      );

      this.updateExploreBody();
    }

    updateExploreBody() {
      const list = this.filtered();
      const ctx = this.ctx();
      const b = this.state.bytes;
      if (this.countEl) this.countEl.textContent = `${list.length} of ${MODELS.length} models`;

      // Reference max for proportional card bars (cap at Llama-3.1-70B * 2 so modern models are readable)
      const refMax = Math.max(computeKvBytes(this.byId["llama-3-1-70b"], ctx, b) * 1.6, 1);

      this.gridHost.innerHTML = "";
      if (list.length === 0) {
        this.gridHost.append(h("div", { class: "ma-empty" }, "No models match those filters. Try clearing search or choosing 'All models'."));
      } else {
        const cards = list.map((m) => {
          const kvBytes = computeKvBytes(m, ctx, b);
          const pct = kvBytes == null ? 0 : Math.min(100, Math.max(2, (kvBytes / refMax) * 100));
          const isSelected = m.id === this.state.selected;
          return h(
            "article",
            {
              class: "ma-card" + (isSelected ? " is-active" : ""),
              tabindex: 0,
              onclick: () => {
                this.state.selected = m.id;
                this.updateExploreBody();
                this.inspectorHost.scrollIntoView({ behavior: "smooth", block: "nearest" });
              },
              onkeydown: (e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  this.state.selected = m.id;
                  this.updateExploreBody();
                }
              },
            },
            h(
              "div",
              { class: "ma-card-head" },
              h(
                "div",
                {},
                h("div", { class: "ma-card-title" }, m.name),
                h("div", { class: "ma-card-org" }, `${m.org} · ${m.year} · ${m.variant}`),
              ),
              h(
                "span",
                { class: "ma-pill " + (m.open === "open" ? "ma-pill--open" : "ma-pill--paper") },
                m.open === "open" ? "Open Weights" : "Paper",
              ),
            ),
            h("div", { class: "ma-attn-headline" }, m.attnShort),
            h(
              "div",
              { class: "ma-tags" },
              (m.tags || []).map(([t, cls]) => h("span", { class: "ma-tag" + (cls ? " ma-tag--" + cls : "") }, t)),
            ),
            h(
              "div",
              { class: "ma-kv-box" },
              kvBytes != null
                ? [
                    h(
                      "div",
                      { class: "ma-kv-row" },
                      h("span", {}, `KV @ ${this.ctxLabel()} (${this.dtypeLabel()})`),
                      h("span", { class: "ma-kv-val" }, fmtBytes(kvBytes)),
                    ),
                    h("div", { class: "ma-bar-track" }, h("div", { class: "ma-bar-fill", style: { width: pct + "%", background: barColor(kvBytes, ctx) } })),
                  ]
                : h("div", { class: "ma-kv-row" }, h("span", {}, "Non-autoregressive"), h("span", { class: "ma-kv-val" }, m.ctx)),
              h(
                "div",
                { class: "ma-card-actions" },
                h(
                  "button",
                  {
                    type: "button",
                    class: "ma-btn",
                    onclick: (e) => {
                      e.stopPropagation();
                      this.state.selected = m.id;
                      this.updateExploreBody();
                      this.inspectorHost.scrollIntoView({ behavior: "smooth", block: "nearest" });
                    },
                  },
                  isSelected ? "Inspecting ↑" : "Rust recipe ↑",
                ),
                h(
                  "button",
                  {
                    type: "button",
                    class: "ma-btn",
                    onclick: (e) => {
                      e.stopPropagation();
                      if (this.state.cmpA !== m.id) this.state.cmpB = m.id;
                      this.state.mode = "compare";
                      this.render();
                    },
                  },
                  "⚖️ Compare",
                ),
              ),
            ),
          );
        });
        this.gridHost.append(h("div", { class: "ma-grid" }, cards));
      }

      this.renderInspector();
    }

    renderInspector() {
      const m = this.byId[this.state.selected] || MODELS[0];
      const ctx = this.ctx();
      const b = this.state.bytes;
      const kvBytes = computeKvBytes(m, ctx, b);
      const kvPerTok = kvBytes != null && m.kv && m.kv.type !== "hybrid_delta" && m.kv.type !== "hybrid_mla_delta" && m.kv.type !== "infini"
        ? fmtBytes(computeKvBytes(m, 1, b)) + "/tok"
        : kvBytes != null
          ? fmtBytes(kvBytes / ctx) + "/tok avg"
          : "N/A";

      const copyBtn = h(
        "button",
        {
          type: "button",
          class: "ma-btn",
          onclick: () => copyText(m.rust, copyBtn),
        },
        "📋 Copy Rust config",
      );

      this.inspectorHost.innerHTML = "";
      this.inspectorHost.append(
        h(
          "section",
          { class: "ma-inspector", "aria-live": "polite" },
          h(
            "div",
            { class: "ma-insp-top" },
            h(
              "div",
              {},
              h("h2", {}, `${m.name} — ${m.attnShort}`),
              h("div", { class: "ma-insp-sub" }, `${m.org} (${m.year}) · ${m.variant} · ${m.open === "open" ? "Open Weights" : "Published Paper"}`),
            ),
            h(
              "div",
              { class: "ma-insp-btns" },
              h(
                "a",
                { class: "ma-btn ma-btn--primary", href: vizHref(m.vizId) },
                "🔬 Visualize in Attention Explorer →",
              ),
              h(
                "a",
                { class: "ma-btn", href: docHref(m.docLink) },
                "📖 Module guide",
              ),
              h(
                "button",
                {
                  type: "button",
                  class: "ma-btn",
                  onclick: () => {
                    this.state.cmpA = m.id;
                    this.state.cmpB = m.id === "deepseek-v3" ? "llama-3-1-70b" : "deepseek-v3";
                    this.state.mode = "compare";
                    this.render();
                  },
                },
                "⚖️ Compare vs another",
              ),
            ),
          ),
          h(
            "div",
            { class: "ma-specs" },
            h("div", { class: "ma-spec" }, h("div", { class: "ma-spec-k" }, "Layers / Dim"), h("div", { class: "ma-spec-v" }, `${m.layers}L · d=${m.dim}`)),
            h("div", { class: "ma-spec" }, h("div", { class: "ma-spec-k" }, "Q Heads / KV Heads"), h("div", { class: "ma-spec-v" }, `${m.qHeads} / ${m.kvHeads}`)),
            h("div", { class: "ma-spec" }, h("div", { class: "ma-spec-k" }, "Head Dim"), h("div", { class: "ma-spec-v" }, `${m.dimHead}`)),
            h("div", { class: "ma-spec" }, h("div", { class: "ma-spec-k" }, "Context Window"), h("div", { class: "ma-spec-v" }, m.ctx)),
            h("div", { class: "ma-spec" }, h("div", { class: "ma-spec-k" }, `KV @ ${this.ctxLabel()} (${this.dtypeLabel()})`), h("div", { class: "ma-spec-v" }, kvBytes != null ? `${fmtBytes(kvBytes)} (${kvPerTok})` : "Bidirectional")),
          ),
          h("div", { class: "ma-why" }, h("strong", {}, "Why the authors chose this attention: "), m.why, h("div", { style: { marginTop: "0.3rem", fontSize: "0.7rem", color: "var(--ma-ink2)" } }, `Positional encoding: ${m.pos} · Scaling: ${m.kvFormula}`)),
          h(
            "div",
            { class: "ma-code-wrap" },
            h("div", { class: "ma-code-bar" }, h("span", {}, `Reproduce ${m.name}'s attention layer in attention-rs`), copyBtn),
            h("pre", { class: "ma-code" }, h("code", {}, m.rust)),
          ),
        ),
      );
    }

    renderCompare() {
      const a = this.byId[this.state.cmpA] || MODELS[0];
      const b = this.byId[this.state.cmpB] || MODELS[2];
      const ctx = this.ctx();
      const bytes = this.state.bytes;
      const kvA = computeKvBytes(a, ctx, bytes);
      const kvB = computeKvBytes(b, ctx, bytes);

      const selA = h(
        "select",
        {
          class: "ma-select",
          "aria-label": "Model A",
          onchange: (e) => {
            this.state.cmpA = e.target.value;
            this.render();
          },
        },
        MODELS.map((m) => h("option", { value: m.id, selected: m.id === a.id }, `${m.name} (${m.org})`)),
      );

      const selB = h(
        "select",
        {
          class: "ma-select",
          "aria-label": "Model B",
          onchange: (e) => {
            this.state.cmpB = e.target.value;
            this.render();
          },
        },
        MODELS.map((m) => h("option", { value: m.id, selected: m.id === b.id }, `${m.name} (${m.org})`)),
      );

      const swapBtn = h(
        "button",
        {
          type: "button",
          class: "ma-btn",
          onclick: () => {
            const tmp = this.state.cmpA;
            this.state.cmpA = this.state.cmpB;
            this.state.cmpB = tmp;
            this.render();
          },
        },
        "⇄ Swap",
      );

      const presets = [
        ["Amazon Ergo 1.1T vs DeepSeek-V3", "amazon-ergo", "deepseek-v3"],
        ["Llama 3.1 70B vs Amazon Ergo 1.1T", "llama-3-1-70b", "amazon-ergo"],
        ["Gemma 3 vs Qwen3-Next", "gemma-3-27b", "qwen3-next"],
        ["GPT-3 175B vs DeepSeek-V3", "gpt-3-175b", "deepseek-v3"],
      ].map(([label, idA, idB]) =>
        h(
          "button",
          {
            type: "button",
            class: "ma-chip",
            onclick: () => {
              this.state.cmpA = idA;
              this.state.cmpB = idB;
              this.render();
            },
          },
          label,
        ),
      );

      let ratioMsg = `Comparing ${a.name} and ${b.name} at ${this.ctxLabel()} tokens (${this.dtypeLabel()}).`;
      if (kvA != null && kvB != null) {
        if (kvA > kvB) {
          ratioMsg = `At ${this.ctxLabel()} tokens (${this.dtypeLabel()}), ${b.name} uses ${(kvA / kvB).toFixed(1)}× less KV cache memory than ${a.name} (${fmtBytes(kvB)} vs ${fmtBytes(kvA)}).`;
        } else if (kvB > kvA) {
          ratioMsg = `At ${this.ctxLabel()} tokens (${this.dtypeLabel()}), ${a.name} uses ${(kvB / kvA).toFixed(1)}× less KV cache memory than ${b.name} (${fmtBytes(kvA)} vs ${fmtBytes(kvB)}).`;
        } else {
          ratioMsg = `At ${this.ctxLabel()} tokens (${this.dtypeLabel()}), both models use the exact same KV cache footprint (${fmtBytes(kvA)}).`;
        }
      }

      const rows = [
        ["Lab / Year", `${a.org} (${a.year})`, `${b.org} (${b.year})`],
        ["Attention type", a.attnShort, b.attnShort],
        ["Layers & Dim", `${a.layers} layers · d = ${a.dim}`, `${b.layers} layers · d = ${b.dim}`],
        ["Q Heads / KV Heads", `${a.qHeads} Q / ${a.kvHeads} KV (d_head=${a.dimHead})`, `${b.qHeads} Q / ${b.kvHeads} KV (d_head=${b.dimHead})`],
        ["Positional scheme", a.pos, b.pos],
        ["Native context", a.ctx, b.ctx],
        [`KV cache @ ${this.ctxLabel()} (${this.dtypeLabel()})`, kvA != null ? fmtBytes(kvA) : "N/A (bidirectional)", kvB != null ? fmtBytes(kvB) : "N/A (bidirectional)"],
        ["Scaling formula", a.kvFormula, b.kvFormula],
        ["Design rationale", a.why, b.why],
      ];

      const makeCodeCard = (m) => {
        const btn = h("button", { type: "button", class: "ma-btn", onclick: () => copyText(m.rust, btn) }, "📋 Copy");
        return h(
          "div",
          { class: "ma-code-wrap" },
          h(
            "div",
            { class: "ma-code-bar" },
            h("span", {}, `${m.name} in attention-rs`),
            h("div", { style: { display: "flex", gap: "0.35rem" } }, h("a", { class: "ma-btn", href: vizHref(m.vizId) }, "🔬 Visualize"), btn),
          ),
          h("pre", { class: "ma-code" }, h("code", {}, m.rust)),
        );
      };

      this.root.append(
        h("div", { class: "ma-compare-bar" }, h("strong", {}, "Model A:"), selA, swapBtn, h("strong", {}, "Model B:"), selB),
        h("div", { class: "ma-filter-group" }, h("span", { class: "ma-filter-label" }, "Popular matchups:"), presets),
        h("div", { class: "ma-compare-callout" }, h("strong", {}, "Key takeaway: "), ratioMsg),
        h(
          "table",
          { class: "ma-compare-table" },
          h("thead", {}, h("tr", {}, h("th", {}, "Property"), h("th", {}, a.name), h("th", {}, b.name))),
          h("tbody", {}, rows.map(([k, va, vb]) => h("tr", {}, h("th", {}, k), h("td", {}, va), h("td", {}, vb)))),
        ),
        h("div", { class: "ma-compare-cols" }, makeCodeCard(a), makeCodeCard(b)),
      );
    }

    renderKvLeaderboard() {
      const ctx = this.ctx();
      const b = this.state.bytes;
      const ranked = MODELS.map((m) => ({ m, bytes: computeKvBytes(m, ctx, b) }))
        .filter((x) => x.bytes != null)
        .sort((x, y) => x.bytes - y.bytes);

      const maxBytes = ranked[ranked.length - 1].bytes;
      // Use log scale visually when max/min ratio > 25 so small MLA/hybrid bars stay legible
      const useLog = maxBytes / Math.max(ranked[0].bytes, 1) > 25;

      const rows = ranked.map(({ m, bytes }, idx) => {
        const pct = useLog
          ? Math.max(4, (Math.log10(bytes / 1e6 + 1) / Math.log10(maxBytes / 1e6 + 1)) * 100)
          : Math.max(2, (bytes / maxBytes) * 100);
        return h(
          "div",
          {
            class: "ma-rank-row",
            title: "Click to inspect Rust config",
            onclick: () => {
              this.state.selected = m.id;
              this.state.mode = "explore";
              this.render();
            },
          },
          h(
            "div",
            { class: "ma-rank-name" },
            `${idx + 1}. ${m.name}`,
            h("span", { class: "ma-rank-sub" }, `${m.org} · ${m.tags[0] ? m.tags[0][0] : m.attnShort}`),
          ),
          h("div", { class: "ma-rank-bar" }, h("div", { style: { width: pct.toFixed(1) + "%", background: barColor(bytes, ctx) } })),
          h("div", { class: "ma-rank-val" }, fmtBytes(bytes)),
        );
      });

      this.root.append(
        h(
          "div",
          { class: "ma-compare-callout" },
          h("strong", {}, `Per-request KV cache ranking at ${this.ctxLabel()} tokens (${this.dtypeLabel()}): `),
          `Smallest footprint first. ${useLog ? "Bar widths use a logarithmic scale so 1 GB hybrid/MLA caches remain visible next to 500+ GB classic MHA. " : ""}Click any model row to jump straight to its attention-rs Rust recipe.`,
        ),
        h("div", { class: "ma-rank-list" }, rows),
      );
    }

    renderFullTable() {
      const ctx = this.ctx();
      const b = this.state.bytes;
      const trs = MODELS.map((m) => {
        const kv = computeKvBytes(m, ctx, b);
        return h(
          "tr",
          {},
          h(
            "td",
            {},
            h(
              "a",
              {
                href: "?model=" + m.id,
                onclick: (e) => {
                  e.preventDefault();
                  this.state.selected = m.id;
                  this.state.mode = "explore";
                  this.render();
                },
              },
              m.name,
            ),
          ),
          h("td", {}, `${m.org} (${m.year})`),
          h("td", {}, m.open === "open" ? "Open" : "Paper"),
          h("td", {}, m.attnShort),
          h("td", {}, `${m.qHeads} / ${m.kvHeads}`),
          h("td", {}, m.ctx),
          h("td", {}, kv != null ? fmtBytes(kv) : "—"),
          h("td", {}, h("a", { href: vizHref(m.vizId) }, "Visualize →")),
        );
      });

      this.root.append(
        h(
          "details",
          { class: "ma-all-details" },
          h("summary", {}, `View all ${MODELS.length} real-world models in one table`),
          h(
            "div",
            { class: "ma-table-scroll" },
            h(
              "table",
              { class: "ma-ref-table" },
              h(
                "thead",
                {},
                h(
                  "tr",
                  {},
                  ["Model", "Lab", "Access", "Attention architecture", "Q / KV heads", "Context", `KV @ ${this.ctxLabel()}`, "Explorer"].map((t) =>
                    h("th", {}, t),
                  ),
                ),
              ),
              h("tbody", {}, trs),
            ),
          ),
        ),
      );
    }
  }

  function boot() {
    const root = document.getElementById("model-atlas");
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    try {
      new ModelAtlas(root);
    } catch (e) {
      console.error("model-atlas", e);
      root.innerHTML = `<p style="color:#c62828">Failed to initialize Model Atlas: ${e.message}</p>`;
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else setTimeout(boot, 0);
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(() => setTimeout(boot, 0));
  }
})();
