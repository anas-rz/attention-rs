# From PyTorch to Rust

Train in PyTorch and serve from Rust. The two sides share one file format, the **bundle**:

```mermaid
flowchart LR
    A["PyTorch model<br/>(attention_rs_bridge.SelfAttention layers)"] -->|"save_bundle(path, model, config)"| B[("bundle.safetensors<br/>weights + JSON config")]
    B -->|"Bundle::load(path)"| C["Rust model<br/>(bundle::build_self_attention)"]
    C --> D["serve: HTTP, CLI, batch jobs"]
```

A bundle is a safetensors file. It holds:

- the model's `state_dict`, with every key prefixed `model.`;
- optional extra tensors, such as a reference input and its output;
- a JSON `config` in the file's metadata.

The parity fixtures use the same format, so the Rust loader is checked by every parity case.

## The Python side

The package `attention_rs_bridge` is in `python/`. It needs `torch` and `safetensors`, plus the
lucidrains package of each module you use. `parity/requirements.txt` pins the versions the tests
run against.

```sh
pip install -e python          # or: sys.path.insert(0, "<repo>/python")
pip install -r parity/requirements.txt
```

### Layers

`SelfAttention(config)` returns the lucidrains module for a config. Its `forward(x, mask=None)`
computes exactly what Rust's `SelfAttention::forward` computes for the same config, so a model
built from these layers can be rebuilt in Rust from the same config.

```python
import torch, torch.nn as nn
import attention_rs_bridge as bridge

cfg = dict(module="mha", dim=256, heads=8, dim_head=32, causal=True, rotary_dim=16)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.attn = bridge.SelfAttention(cfg)      # an ordinary nn.Module: train it, .to("cuda"), ...
        self.ff = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Linear(1024, 256))

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm(x), mask)
        return x + self.ff(x)

model = Block()
# ... train ...
bridge.save_bundle("block.safetensors", model, {"attention": cfg})
```

The returned object *is* the lucidrains module; only its `forward` is replaced. So its
`state_dict` has the lucidrains parameter names, it trains like any module, and positional
helpers (rotary tables, ALiBi) move with `.to(device)` but aren't exported. They have no learned
weights, and Rust recomputes them.

`build_module(config)` returns the plain lucidrains module for any config, including those that
aren't sequence layers (AlphaFold2, IPA, axial, ISAB, …). Build those in Rust with their typed
constructors from `Bundle::var_builder`.

### Bundles

```python
bridge.save_bundle(path, model, config, tensors={"x": x, "y": y})   # model or state_dict
state, config, tensors = bridge.load_bundle(path)                   # e.g. to resume in PyTorch
```

`config` is any JSON-serialisable dict. For a single layer, use the layer config itself. For a
model, nest the layer configs in your own config (as above), so the Rust side can find them.

## The Rust side

`attention_rs::bundle` is behind the `bundle` feature, which is on by default.

```rust
use attention_rs::bundle::{Bundle, build_self_attention};
use candle_core::{DType, Device};

let bundle = Bundle::load("block.safetensors", &Device::Cpu)?;
let vb = bundle.var_builder(DType::F32);           // weights, `model.` stripped
let attn = build_self_attention(&bundle.config()["attention"], vb.pp("attn"))?;
let y = attn.forward(&x, None)?;
```

| API | Use |
|---|---|
| `Bundle::load(path, &device)`, `Bundle::from_bytes` | read a bundle |
| `bundle.config()` | the JSON config (`serde_json::Value`) |
| `bundle.var_builder(dtype)` | a `VarBuilder` over the weights, for any module or candle-nn layer |
| `bundle.tensor(name)` | an extra tensor saved with the weights |
| `bundle.self_attention()` | when the bundle is one layer: build it |
| `bundle::build_self_attention(cfg, vb)` | build a sequence layer from its config; returns `Box<dyn SelfAttention + Send + Sync>` |
| `bundle::attention_config(cfg)`, `bundle::lsh_config(cfg)` | typed configs, e.g. for cross-attention or explicit LSH rotations |

The rest of a model (embeddings, norms, feed-forward layers, heads) is ordinary candle-nn, loaded
from the same `VarBuilder` under the PyTorch names. A missing parameter or a shape mismatch is an
error when the model is built.

## Example: a character-level language model

`examples/char_lm/` is a complete example. It trains a small character-level language model on this
repository's documentation, exports it, checks it, generates text and serves it over HTTP.

```sh
# 1. train in PyTorch (a few minutes on a laptop CPU) and export the bundle
parity/.venv/bin/python examples/char_lm/train.py --out char_lm.safetensors

# 2. check that Rust computes the same model: compares against logits PyTorch saved in the bundle
cargo run --release --example char_lm -- check char_lm.safetensors

# 3. generate, or serve
cargo run --release --example char_lm -- generate char_lm.safetensors "Attention is" 200
cargo run --release --example char_lm -- serve char_lm.safetensors 127.0.0.1:8080
curl 'http://127.0.0.1:8080/generate?prompt=Attention%20is&tokens=100&temperature=0.8'
```

To train with a different attention layer, pass `--attention local_mha` (or `linear`,
`performer`, `flash`). The Rust side reads the layer type from the bundle, so it needs no changes.

The model (`CharLM` in `train.py`, `CharLm` in `main.rs`) has:

- token and learned position embeddings;
- `depth` pre-norm blocks of attention plus a GELU feed-forward;
- a final LayerNorm and a linear head.

The server is a small `std::net` HTTP loop that shares one model across connection threads. It
shows the pattern rather than being a production server. Generation reruns the whole context for
each new character, since there is no KV cache yet.

## Supported layers and their config keys

Every config has `module`, `dim`, `heads` and `dim_head`; GAU and FLASH are single-headed and take
no `heads` or `dim_head`. Configs may carry extra keys, which both sides ignore. Boolean keys left
out of a Rust config default to `false`, but the Python builders require the keys listed here.

| `module` | lucidrains class | Other keys |
|---|---|---|
| `mha` | `x_transformers.Attention` | `causal`; optional `kv_heads`, `rotary_dim`, `alibi`, `rel_pos` (`{"kind": "t5", num_buckets, max_distance}` or `{"kind": "dynamic", dim, depth, log_distance, norm}`), `xt` (x-transformers kwargs) |
| `memory_efficient` | `memory_efficient_attention_pytorch.Attention` | `causal`, `q_bucket_size`, `k_bucket_size` |
| `linear` | `linear_attention_transformer.SelfAttention` | `causal` |
| `performer` | `performer_pytorch.SelfAttention` | `causal`, `nb_features`; Rust only: `causal_key_stabilizer` (`"per_sequence"`, default, as PyTorch; or `"none"`) |
| `linformer` | `linformer.LinformerSelfAttention` | `seq_len`, `k`, `share_kv` |
| `nystrom` | `nystrom_attention.NystromAttention` | `num_landmarks`, `pinv_iterations`, `residual`, `residual_conv_kernel` |
| `local_mha` | `local_attention.LocalMHA` | `causal`, `window_size`, `exact_windowsize` |
| `fastformer` | `fast_transformer_pytorch.FastAttention` | `rotary`, `n` (max length) |
| `memory_compressed` | `memory_compressed_attention.MemoryCompressedAttention` | `causal`, `compression_factor` |
| `rela` | `rela_transformer.ReLA` | `causal`, `num_memory_kv`, `relu_squared` |
| `gau` | `flash_pytorch.GAU` | `causal`, `query_key_dim`, `add_residual`, `laplace`, `norm` (`"layer"` / `"scale"`) |
| `flash` | `flash_pytorch.FLASH` | `causal`, `group_size`, `query_key_dim`, `norm`, `shift_tokens`, `laplace`, `reduce_group`; optional `rotary_dim` |
| `long_short` | `long_short_transformer.LongShortAttention` | `causal`, `window_size`, `segment_size`, `r` |
| `h_transformer` | `h_transformer_1d.HAttention1D` | `block_size`, `rotary` |
| `agent` | `agent_attention_pytorch.AgentSelfAttention` | `num_agent_tokens`, `talking_heads`, `gate` |
| `taylor` | `taylor_series_linear_attention.TaylorSeriesLinearAttn` | `one_headed_kv`, `rotary_emb`, `gate_value_heads`, `prenorm`, `shift_tokens`, `remove_even_power_dups` |
| `infini` | `infini_transformer_pytorch.CausalAttention` | `segment_len`, `use_mem_delta_rule`, `learned_delta_update` |
| `perceiver` | `perceiver_pytorch.Attention` (or `PreNorm`) | `queries_contribute_kv`, `prenorm`, `inverted` (must be false for a layer) |
| `sinkhorn` | `sinkhorn_transformer.SinkhornSelfAttention` | `causal`, `n` (max length), `bucket_size`, `n_top_buckets`, `n_sortcut`, `simple_sort_net`, `n_local_attn_heads`; optional `kv_bucket_size` |
| `routing` | `routing_transformer.SelfAttention` | `causal`, `n` (max length), `window_size`, `local_attn_heads`, `shared_qk`, `rotary`; optional `local_attn_window_size`, `local_attn_radius_blocks`, `num_mem_kv` |
| `reformer` | `reformer_pytorch.LSHSelfAttention` | `causal`, `bucket_size`, `n_hashes`, `rotations_per_head`, `attend_across_buckets`, `num_mem_kv`, `one_value_head`, `use_full_attn`, `rotary` |
| `nsa` | `native_sparse_attention_pytorch.SparseAttention` | `causal`, `sliding_window_size`, `compress_block_size`, `compress_block_sliding_stride`, `selection_block_size`, `num_selected_blocks`; optional `kv_heads`, `num_compressed_mem_kv`, `use_diff_topk`, `share_selected_kv` |
| `block_recurrent` | `block_recurrent_transformer_pytorch.AttentionBlock` | `block_width`, `num_state_vectors`, `qk_rmsnorm`, `xpos_scale_base` |

## What is checked

- **Every supported module, end to end.** `parity/generate.py` builds each module with
  `SelfAttention(config)` and writes it with `save_bundle`. A fresh layer loads it back with
  `load_bundle` (strictly) and must give the same output. Then `tests/bridge.rs` loads each bundle
  with `Bundle::load` and must reproduce the PyTorch output. The differences are between 2e-8 and
  1.3e-5, within the parity tolerance.
- **The config mapping.** The 125 parity cases build their Rust layers through
  `bundle::build_self_attention`. Mutating the mapping, for example by ignoring a config key, makes
  parity cases fail.
- **The example model.** `char_lm check` compares Rust's logits with PyTorch's on the prompt saved
  in the bundle.

## Limits

- **Inference only.** The weights are trained in PyTorch; nothing here trains in Rust.
- **f32 on the CPU is what's tested.** Other candle devices and dtypes work as far as candle
  supports the operations, but they aren't compared against PyTorch.
- **Reformer's LSH path is not deterministic in PyTorch.** PyTorch draws new random rotations on
  every call, while Rust uses fixed seeded ones, so outputs match only on the exact-attention
  path.
- **Training-time behaviour isn't exported.** This covers dropout, Routing's k-means EMA updates
  and commitment loss. The Rust side runs the eval-mode forward.
