//! Serve a character-level language model trained in PyTorch (`examples/char_lm/train.py`).
//!
//! The bundle holds the PyTorch `state_dict` and a config. The attention layers come from
//! `attention_rs::bundle::build_self_attention`; the rest of the model (embeddings, LayerNorms,
//! feed-forward, head) is plain candle-nn with the same parameter names as the PyTorch model.
//!
//! ```sh
//! cargo run --release --example char_lm -- check    char_lm.safetensors
//! cargo run --release --example char_lm -- generate char_lm.safetensors "Attention is" 200
//! cargo run --release --example char_lm -- serve    char_lm.safetensors 127.0.0.1:8080
//! curl 'http://127.0.0.1:8080/generate?prompt=Attention%20is&tokens=100'
//! ```

use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use attention_rs::bundle::{Bundle, DynSelfAttention, attention_config, build_self_attention};
use attention_rs::cache::{CachedAttention, KvCache};
use attention_rs::mha::Attention;
use attention_rs::utils::Rng;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, Module, VarBuilder, embedding, layer_norm, linear};
use serde_json::{Value, json};

enum BlockAttn {
    Mha(Box<Attention>),
    Dyn(DynSelfAttention),
}

impl BlockAttn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Mha(a) => attention_rs::SelfAttention::forward(a.as_ref(), x, None),
            Self::Dyn(a) => a.forward(x, None),
        }
    }

    fn forward_cached(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        match self {
            Self::Mha(a) => a.forward_cached(x, None, cache),
            Self::Dyn(_) => candle_core::bail!("KV cache is only enabled for causal mha blocks"),
        }
    }
}

struct Block {
    residual_attn: bool,
    norm1: LayerNorm,
    attn: BlockAttn,
    norm2: LayerNorm,
    ff_in: Linear,
    ff_out: Linear,
}

impl Block {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.attn.forward(&self.norm1.forward(x)?)?;
        // FLASH and GAU add their input themselves, as in train.py.
        let x = if self.residual_attn { (x + a)? } else { a };
        let h = self.ff_in.forward(&self.norm2.forward(&x)?)?.gelu_erf()?;
        x + self.ff_out.forward(&h)?
    }

    fn forward_cached(&self, x: &Tensor, cache: &mut KvCache) -> Result<Tensor> {
        let a = self.attn.forward_cached(&self.norm1.forward(x)?, cache)?;
        let x = if self.residual_attn { (x + a)? } else { a };
        let h = self.ff_in.forward(&self.norm2.forward(&x)?)?.gelu_erf()?;
        x + self.ff_out.forward(&h)?
    }
}

/// The same model as `CharLM` in train.py.
struct CharLm {
    vocab: Vec<char>,
    max_len: usize,
    use_kv_cache: bool,
    tok_emb: Embedding,
    pos_emb: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Linear,
    device: Device,
}

impl CharLm {
    fn load(bundle: &Bundle) -> Result<Self> {
        let cfg = bundle.config();
        let get = |k: &str| {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| candle_core::Error::msg(format!("config.{k}")))
        };
        let vocab: Vec<char> = cfg["vocab"].as_str().unwrap_or_default().chars().collect();
        let (dim, depth, max_len) = (get("dim")?, get("depth")?, get("max_len")?);
        let attention = &cfg["attention"];
        let module = attention["module"].as_str().unwrap_or_default();
        let use_kv_cache = module == "mha" && attention["causal"].as_bool().unwrap_or(false);
        let vb: VarBuilder = bundle.var_builder(DType::F32);
        let blocks = (0..depth)
            .map(|i| -> Result<Block> {
                let b = vb.pp(format!("blocks.{i}"));
                let attn = if use_kv_cache {
                    BlockAttn::Mha(Box::new(Attention::new(
                        attention_config(attention)?,
                        b.pp("attn"),
                    )?))
                } else {
                    BlockAttn::Dyn(build_self_attention(attention, b.pp("attn"))?)
                };
                Ok(Block {
                    residual_attn: !matches!(module, "flash" | "gau"),
                    norm1: layer_norm(dim, 1e-5, b.pp("norm1"))?,
                    attn,
                    norm2: layer_norm(dim, 1e-5, b.pp("norm2"))?,
                    ff_in: linear(dim, 4 * dim, b.pp("ff.0"))?,
                    ff_out: linear(4 * dim, dim, b.pp("ff.2"))?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            tok_emb: embedding(vocab.len(), dim, vb.pp("tok_emb"))?,
            pos_emb: embedding(max_len, dim, vb.pp("pos_emb"))?,
            blocks,
            norm: layer_norm(dim, 1e-5, vb.pp("norm"))?,
            head: linear(dim, vocab.len(), vb.pp("head"))?,
            vocab,
            max_len,
            use_kv_cache,
            device: vb.device().clone(),
        })
    }

    /// `ids`: `(b, n)` u32 → logits `(b, n, vocab)`.
    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        let n = ids.dim(1)?;
        let pos = Tensor::arange(0u32, n as u32, &self.device)?;
        let mut x = self
            .tok_emb
            .forward(ids)?
            .broadcast_add(&self.pos_emb.forward(&pos)?)?;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }
        self.head.forward(&self.norm.forward(&x)?)
    }

    /// Incremental forward pass for a chunk of `n` token ids starting at position `pos_offset`.
    fn forward_cached(
        &self,
        ids: &Tensor,
        pos_offset: usize,
        caches: &mut [KvCache],
    ) -> Result<Tensor> {
        let n = ids.dim(1)?;
        let pos = Tensor::arange(pos_offset as u32, (pos_offset + n) as u32, &self.device)?;
        let mut x = self
            .tok_emb
            .forward(ids)?
            .broadcast_add(&self.pos_emb.forward(&pos)?)?;
        for (block, cache) in self.blocks.iter().zip(caches.iter_mut()) {
            x = block.forward_cached(&x, cache)?;
        }
        self.head.forward(&self.norm.forward(&x)?)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        // Characters outside the training vocabulary are dropped.
        text.chars()
            .filter_map(|c| self.vocab.iter().position(|&v| v == c).map(|i| i as u32))
            .collect()
    }

    fn sample_last(&self, logits: &Tensor, temperature: f64, rng: &mut Rng) -> Result<usize> {
        let logits = logits.squeeze(0)?;
        let last = logits.get(logits.dim(0)? - 1)?;
        let probs = candle_nn::ops::softmax_last_dim(&(last / temperature)?)?.to_vec1::<f32>()?;
        let mut u = rng.uniform() as f32;
        let mut next = probs.len() - 1;
        for (i, p) in probs.iter().enumerate() {
            if u < *p {
                next = i;
                break;
            }
            u -= p;
        }
        Ok(next)
    }

    /// Sample `tokens` characters after `prompt`. Uses pre-allocated KV caches for causal `mha`
    /// models (rewinding the window when `pos` reaches `max_len`); falls back to full-window
    /// evaluation for other attention modules.
    fn generate(&self, prompt: &str, tokens: usize, temperature: f64, seed: u64) -> Result<String> {
        let mut ids = self.encode(prompt);
        if ids.is_empty() {
            ids.push(0);
        }
        let mut rng = Rng::new(seed);
        let mut out = String::new();
        if self.use_kv_cache {
            let mut caches: Vec<KvCache> = (0..self.blocks.len())
                .map(|_| KvCache::new(self.max_len))
                .collect();
            let window = &ids[ids.len().saturating_sub(self.max_len)..];
            let input = Tensor::new(window, &self.device)?.unsqueeze(0)?;
            let mut logits = self.forward_cached(&input, 0, &mut caches)?;
            for _ in 0..tokens {
                let next = self.sample_last(&logits, temperature, &mut rng)?;
                ids.push(next as u32);
                out.push(self.vocab[next]);
                let pos = caches[0].seq_len();
                if pos < self.max_len {
                    let tok = Tensor::new(&[next as u32], &self.device)?.unsqueeze(0)?;
                    logits = self.forward_cached(&tok, pos, &mut caches)?;
                } else {
                    // Window full: reset caches (reusing pre-allocated buffers) and re-prefill the
                    // latest `max_len` tokens so learned positional embeddings stay in range.
                    for c in &mut caches {
                        c.reset();
                    }
                    let window = &ids[ids.len().saturating_sub(self.max_len)..];
                    let input = Tensor::new(window, &self.device)?.unsqueeze(0)?;
                    logits = self.forward_cached(&input, 0, &mut caches)?;
                }
            }
            return Ok(out);
        }

        for _ in 0..tokens {
            let window = &ids[ids.len().saturating_sub(self.max_len)..];
            let input = Tensor::new(window, &self.device)?.unsqueeze(0)?;
            let logits = self.forward(&input)?;
            let next = self.sample_last(&logits, temperature, &mut rng)?;
            ids.push(next as u32);
            out.push(self.vocab[next]);
        }
        Ok(out)
    }
}

/// Compare with the logits PyTorch saved for its reference prompt.
fn check(model: &CharLm, bundle: &Bundle) -> Result<()> {
    let ids = bundle
        .tensor("ref_ids")
        .expect("ref_ids")
        .to_dtype(DType::U32)?;
    let expected = bundle.tensor("ref_logits").expect("ref_logits");
    let got = model.forward(&ids)?;
    let diff: f32 = (got - expected)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar()?;
    let scale: f32 = expected.abs()?.flatten_all()?.max(0)?.to_scalar()?;
    println!("max |rust - torch| over the reference logits: {diff:.2e} (logits up to {scale:.1})");
    let ok = diff <= 1e-4 + 1e-4 * scale;
    println!(
        "{}",
        if ok {
            "OK: Rust computes the PyTorch model"
        } else {
            "MISMATCH"
        }
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == key).then(|| percent_decode(v))
    })
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => {
                match u8::from_str_radix(
                    std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or(""),
                    16,
                ) {
                    Ok(b) => {
                        out.push(b);
                        i += 2;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            b => out.push(b),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn respond(stream: &mut TcpStream, status: &str, body: &Value) {
    let body = body.to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
}

fn handle(model: &CharLm, mut stream: TcpStream) {
    let mut line = String::new();
    if BufReader::new(&stream).read_line(&mut line).is_err() {
        return;
    }
    let target = line.split_whitespace().nth(1).unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    match path {
        "/health" => respond(&mut stream, "200 OK", &json!({"status": "ok"})),
        "/generate" => {
            let prompt = query_param(query, "prompt").unwrap_or_default();
            let tokens = query_param(query, "tokens")
                .and_then(|t| t.parse().ok())
                .unwrap_or(100usize)
                .min(1000);
            let temperature = query_param(query, "temperature")
                .and_then(|t| t.parse().ok())
                .unwrap_or(0.8f64)
                .max(1e-3);
            let seed = query_param(query, "seed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0u64);
            let start = Instant::now();
            match model.generate(&prompt, tokens, temperature, seed) {
                Ok(completion) => {
                    let ms = start.elapsed().as_secs_f64() * 1e3;
                    respond(
                        &mut stream,
                        "200 OK",
                        &json!({"prompt": prompt, "completion": completion, "tokens": tokens, "ms": ms}),
                    )
                }
                Err(e) => respond(
                    &mut stream,
                    "500 Internal Server Error",
                    &json!({"error": e.to_string()}),
                ),
            }
        }
        _ => respond(
            &mut stream,
            "404 Not Found",
            &json!({"error": "try /generate?prompt=...&tokens=100"}),
        ),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: char_lm <check|generate|serve> <bundle.safetensors> [prompt tokens | addr]";
    let (Some(cmd), Some(path)) = (args.get(1), args.get(2)) else {
        eprintln!("{usage}");
        std::process::exit(2);
    };
    // `ATTN_DEVICE=cuda` runs on the first CUDA GPU (build with `--features cuda`).
    let device = match std::env::var("ATTN_DEVICE").as_deref() {
        Ok("cuda") => Device::new_cuda(0)?,
        _ => Device::Cpu,
    };
    let bundle = Bundle::load(path, &device)?;
    let model = CharLm::load(&bundle)?;
    println!(
        "loaded {path}: {} blocks of {} attention",
        model.blocks.len(),
        bundle.config()["attention"]["module"]
    );
    match cmd.as_str() {
        "check" => check(&model, &bundle)?,
        "generate" => {
            let prompt = args
                .get(3)
                .map(String::as_str)
                .unwrap_or("Attention mechanisms in Rust");
            let tokens = args.get(4).and_then(|t| t.parse().ok()).unwrap_or(200);
            let start = Instant::now();
            let completion = model.generate(prompt, tokens, 0.8, 0)?;
            let secs = start.elapsed().as_secs_f64();
            println!("{prompt}{completion}");
            println!(
                "\n({:.0} chars/s, {} threads)",
                tokens as f64 / secs,
                candle_core::utils::get_num_threads()
            );
        }
        // Used by bench/bench.py: time one forward pass over a full `max_len` window.
        "bench" => {
            let min_secs: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let max_iters: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(50);
            let ids: Vec<u32> = (0..model.max_len)
                .map(|i| (i * 7 % model.vocab.len()) as u32)
                .collect();
            let input = Tensor::new(ids.as_slice(), &model.device)?.unsqueeze(0)?;
            for _ in 0..2 {
                model.forward(&input)?;
            }
            model.device.synchronize()?;
            let mut times = Vec::new();
            let start = Instant::now();
            while times.len() < max_iters
                && (times.len() < 5 || start.elapsed().as_secs_f64() < min_secs)
            {
                let t = Instant::now();
                model.forward(&input)?;
                model.device.synchronize()?;
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{}",
                json!({"median_ms": times[times.len() / 2], "iters": times.len()})
            );
        }
        "serve" => {
            let addr = args.get(3).map(String::as_str).unwrap_or("127.0.0.1:8080");
            let listener = TcpListener::bind(addr)
                .map_err(|e| candle_core::Error::msg(format!("bind {addr}: {e}")))?;
            println!("serving on http://{addr}/generate?prompt=...&tokens=100");
            let model = Arc::new(model);
            for stream in listener.incoming().flatten() {
                let model = Arc::clone(&model);
                std::thread::spawn(move || handle(&model, stream));
            }
        }
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    }
    Ok(())
}
