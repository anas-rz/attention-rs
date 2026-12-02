# Text-Only & Local CPU LLM Control (Zero Code)

<div class="ar-page-banner" markdown="0">
  <div>
    <div class="ar-eyebrow">Built for 0.5B–3B Local CPU LLMs · Zero Code Required · Works on Free CPU Colab</div>
    <h1>Train, Save &amp; Serve Models Using Text Only</h1>
    <p>Drive <code>attention-rs</code> from a tiny local CPU LLM (Qwen2.5-0.5B/1.5B, Llama-3.2-1B, Gemma-3-1B via Ollama, llama.cpp, or HuggingFace CPU) — or type plain English directly — to create, train, test, fine-tune, save <code>.safetensors</code> weights, and launch an HTTP inference server with zero coding.</p>
  </div>
  <div>
    <a class="ar-cta ar-cta--primary" href="https://colab.research.google.com/github/anas-rz/attention-rs/blob/main/notebooks/local_llm_cpu_colab.ipynb" target="_blank" rel="noopener">▶ Open CPU-Only Colab ↗</a>
    <a class="ar-cta" href="../llms.txt">📄 View llms.txt</a>
  </div>
</div>

## Why small local CPU LLMs work reliably here

Small models (`0.5B–3B` running on CPU) struggle with 40-tool APIs and deeply nested schemas.
`attention-rs` solves this with `attention_rs::llm_api::LlmSession` and `examples/llm_agent.rs`:

- **Ultra-compact 1-line grammar** (`< 220` tokens of system prompt!) that even a `0.5B` CPU model
  emits reliably — plus automatic plain-English fallback if the LLM outputs natural language;
- **Token-efficient responses** (`OK | train | trained 'amazon-ergo-auto' for 6 epochs: loss 1.24 -> 0.08`)
  that never blow a tiny `2K–4K` context window;
- **Built-in zero-dependency HTTP server** (`SERVE port=8080`) exposing `GET /health`, `GET /info`,
  and `POST /infer` straight from a text command;
- **Standard [`llms.txt`](llms.txt)** at the root of the repo and docs site so any coding agent
  or local LLM learns the entire protocol in one fetch.

## 1. Talk to `attention-rs` directly (zero LLM download, zero code)

```sh
cargo run --release --example llm_agent -- --exec \
  "create amazon ergo dim=64 blocks=2, train for 6 epochs, test it, fine-tune freezing 1 block for 2 epochs, save weights to work/ergo.safetensors, infer prompt=Attention steps=8"
```

Or open the interactive text shell:

```sh
cargo run --release --example llm_agent
```

And type plain English or 1-line commands:

```text
create deepseek mla dim=64 blocks=2
train for 6 epochs
eval
save work/mla.safetensors
serve port=8080
```

Once `serve port=8080` is running, any client can query your trained Rust model over HTTP:

```sh
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/infer -H "Content-Type: application/json" \
  -d '{"prompt":"Attention","steps":12}'
```

## 2. Plug in any small local CPU LLM (Ollama, `llama.cpp`, or Colab CPU)

Use `python/auto_transformer/local_llm_agent.py` to chat in plain English with your favorite tiny
CPU model:

```sh
# Option A: Ollama on your laptop CPU (Qwen2.5 0.5B/1.5B, Llama 3.2 1B, Gemma 3 1B)
python3 python/auto_transformer/local_llm_agent.py --backend ollama --model qwen2.5:1.5b

# Option B: Free CPU-only Google Colab (HuggingFace transformers on CPU, no GPU needed!)
python3 python/auto_transformer/local_llm_agent.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct

# Option C: llama.cpp llama-server or LM Studio (any OpenAI-compatible local server)
python3 python/auto_transformer/local_llm_agent.py --backend openai \
  --base-url http://127.0.0.1:8080/v1 --model local

# Option D: Zero-download offline mode (built-in Rust NL parser)
python3 python/auto_transformer/local_llm_agent.py --backend builtin
```

## 3. Command & JSON tool-calling reference

Every line sent to `examples/llm_agent.rs` accepts **plain English**, **1-line DSL commands**,
**flat JSON** (`{"action":"train","epochs":6}`), or **OpenAI/Ollama tool calls**
(`{"name":"train","arguments":{"epochs":6}}`). Run `llm_agent --tools` to print the full schema.

| Command | Example | What it does |
|---|---|---|
| `PRESETS` | `PRESETS` | Lists all 9 architectures across Text, Image, Audio, Video & Multimodal |
| `CREATE` | `CREATE amazon-ergo dim=64 blocks=2` | Instantiates any preset (`amazon-ergo`, `llama3`, `deepseek-mla`, `qwen3-next`, `diff-transformer`, `vit`, `audio-ast`, `video-timesformer`, `mmdit`) |
| `DATA` | `DATA path=work/data` or `DATA synthetic` | Loads a standardized ATDS v1 dataset directory or generates a matching synthetic dataset |
| `TRAIN` | `TRAIN epochs=6 batch=8 lr=0.005` | Trains the active model (auto-generates data if none loaded) |
| `EVAL` | `EVAL split=test` | Evaluates loss & token/class accuracy |
| `FINETUNE` | `FINETUNE freeze=1 epochs=3 lr=0.001` | Freezes stem + first `N` blocks and fine-tunes deeper layers & head |
| `SAVE` | `SAVE path=work/model.safetensors` | Writes self-describing `.safetensors` (model spec + weights in one file) |
| `LOAD` | `LOAD path=work/model.safetensors` | Restores a saved `.safetensors` checkpoint for inference, fine-tuning, or serving |
| `INFER` | `INFER prompt="Hello" steps=12` | Runs text generation (LM) or class prediction |
| `SERVE` | `SERVE port=8080` | Launches live Rust HTTP JSON inference server (`/health`, `/info`, `/infer`) |
| `STATUS` | `STATUS` | Prints active model, dataset size, last loss/accuracy, and checkpoint path |
