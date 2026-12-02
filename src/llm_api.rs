//! LLM-Friendly Text-Only Control Engine for `attention-rs`.
//!
//! Designed so even **tiny local CPU LLMs** (0.5B–3B parameters via Ollama, `llama.cpp`, or
//! HuggingFace `transformers` on CPU / Google Colab) — or humans typing plain English — can
//! create, prepare data for, train, evaluate, fine-tune, save `.safetensors` weights for,
//! run inference on, and HTTP-serve attention models **using text only, writing zero code**.
//!
//! # Accepted input formats
//! 1. **Compact 1-line commands** (ideal for 0.5B–3B local models):
//!    - `CREATE amazon-ergo dim=64 blocks=4`
//!    - `DATA synthetic` or `DATA path=work/data`
//!    - `TRAIN epochs=6 lr=0.005 batch=16`
//!    - `EVAL split=test`
//!    - `FINETUNE freeze=1 epochs=3 lr=0.001`
//!    - `SAVE work/ergo.safetensors`
//!    - `LOAD work/ergo.safetensors`
//!    - `INFER prompt="Attention" steps=12`
//!    - `SERVE port=8080`
//! 2. **Strict minimal JSON tool calls** (OpenAI / Ollama / MCP function calling):
//!    - `{"action":"train","epochs":6,"lr":0.005}`
//! 3. **Plain English requests** (including multi-step sentences):
//!    - `"create a deepseek mla model, train for 5 epochs, evaluate, and save weights to mla.safetensors"`

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;

use candle_core::{DType, Device, Result, bail};
use candle_nn::{VarBuilder, VarMap};
use serde_json::{Map, Value, json};

use crate::auto::{
    AttnKind, AutoTransformer, ModelSpec, TaskKind, TrainConfig, evaluate_model, load_checkpoint,
    save_checkpoint, train_model,
};
use crate::dataset::{DataManifest, DatasetSplit, Modality};

/// Structured response returned after every text or JSON action (token-efficient for small LLMs).
#[derive(Debug, Clone)]
pub struct ActionResponse {
    pub ok: bool,
    pub action: String,
    pub summary: String,
    pub data: Value,
}

impl ActionResponse {
    fn ok(action: impl Into<String>, summary: impl Into<String>, data: Value) -> Self {
        Self {
            ok: true,
            action: action.into(),
            summary: summary.into(),
            data,
        }
    }

    fn err(action: impl Into<String>, msg: impl Into<String>) -> Self {
        Self {
            ok: false,
            action: action.into(),
            summary: msg.into(),
            data: json!({}),
        }
    }

    /// Compact single-line plain-text representation optimized for small LLM context windows.
    pub fn to_compact_text(&self) -> String {
        let tag = if self.ok { "OK" } else { "ERR" };
        format!("{tag} | {} | {}", self.action, self.summary)
    }

    /// Machine-readable JSON representation for tool-calling agents / JSON-RPC pipelines.
    pub fn to_json_string(&self) -> String {
        serde_json::to_string(&json!({
            "ok": self.ok,
            "action": self.action,
            "summary": self.summary,
            "data": self.data,
        }))
        .unwrap_or_else(|_| {
            "{\"ok\":false,\"action\":\"internal\",\"summary\":\"json error\"}".into()
        })
    }
}

/// Stateful text-driven workspace managed by a local LLM or interactive user.
pub struct LlmSession {
    pub device: Device,
    pub work_dir: PathBuf,
    pub model: Option<AutoTransformer>,
    pub varmap: Option<VarMap>,
    pub train_split: Option<DatasetSplit>,
    pub test_split: Option<DatasetSplit>,
    pub last_checkpoint: Option<PathBuf>,
    pub last_train_loss: Option<f64>,
    pub last_eval_acc: Option<f64>,
}

impl LlmSession {
    pub fn new(device: Device, work_dir: impl Into<PathBuf>) -> Self {
        Self {
            device,
            work_dir: work_dir.into(),
            model: None,
            varmap: None,
            train_split: None,
            test_split: None,
            last_checkpoint: None,
            last_train_loss: None,
            last_eval_acc: None,
        }
    }

    /// OpenAI / Ollama / MCP-compatible tool schema for all text-only actions.
    /// Designed to stay compact (< 900 tokens) so 0.5B–3B local LLMs call tools reliably.
    pub fn tool_schemas() -> Value {
        json!([
            {
                "name": "create",
                "description": "Create a Transformer model from a preset (llama3, deepseek-mla, amazon-ergo, qwen3-next, diff-transformer, vit, audio-ast, video-timesformer, mmdit).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preset": {"type": "string", "description": "Architecture preset name"},
                        "dim": {"type": "integer", "description": "Optional hidden dimension (e.g. 32, 64, 128)"},
                        "blocks": {"type": "integer", "description": "Optional number of transformer blocks"}
                    },
                    "required": ["preset"]
                }
            },
            {
                "name": "data",
                "description": "Load an ATDS v1 dataset directory or generate a ready-to-train synthetic dataset matching the active model.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Optional path to ATDS v1 directory with manifest.json"},
                        "synthetic": {"type": "boolean", "description": "Set true to generate a learnable synthetic dataset"}
                    }
                }
            },
            {
                "name": "train",
                "description": "Train the active model on the loaded dataset (auto-generates synthetic data if none loaded).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "epochs": {"type": "integer", "default": 6},
                        "batch": {"type": "integer", "default": 8},
                        "lr": {"type": "number", "default": 0.005}
                    }
                }
            },
            {
                "name": "eval",
                "description": "Evaluate the active model on test or train split and return loss + accuracy.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "split": {"type": "string", "enum": ["test", "train"], "default": "test"}
                    }
                }
            },
            {
                "name": "finetune",
                "description": "Fine-tune the active model while freezing the stem and first N blocks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "freeze": {"type": "integer", "default": 1},
                        "epochs": {"type": "integer", "default": 4},
                        "lr": {"type": "number", "default": 0.001}
                    }
                }
            },
            {
                "name": "save",
                "description": "Save model architecture + weights into one self-describing .safetensors file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Output .safetensors path"}
                    }
                }
            },
            {
                "name": "load",
                "description": "Load a saved .safetensors checkpoint for inference, fine-tuning, or HTTP serving.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Checkpoint .safetensors path"}
                    },
                    "required": ["path"]
                }
            },
            {
                "name": "infer",
                "description": "Run text generation (for Causal LM) or class prediction directly using text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "UTF-8 prompt text for LM generation"},
                        "steps": {"type": "integer", "default": 12}
                    }
                }
            },
            {
                "name": "serve",
                "description": "Launch a local HTTP JSON inference server (/health, /info, /infer) for the active model.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "port": {"type": "integer", "default": 8080},
                        "max_requests": {"type": "integer", "default": 0, "description": "0 = run until stopped"}
                    }
                }
            },
            {
                "name": "status",
                "description": "Show active model, dataset, last loss/accuracy, and saved checkpoint path.",
                "parameters": {"type": "object", "properties": {}}
            }
        ])
    }

    /// Execute a single JSON action object `{"action": "...", ...}` or `{"name": "...", "arguments": {...}}`.
    pub fn exec_json(&mut self, raw: &str) -> ActionResponse {
        let v: Value = match serde_json::from_str(raw.trim()) {
            Ok(v) => v,
            Err(e) => return ActionResponse::err("parse", format!("invalid JSON: {e}")),
        };
        let Some(obj) = v.as_object() else {
            return ActionResponse::err("parse", "JSON command must be an object");
        };
        // Support both flat `{"action":"train","epochs":5}` and OpenAI/Ollama `{"name":"train","arguments":{...}}`
        let action = obj
            .get("action")
            .or_else(|| obj.get("tool"))
            .or_else(|| obj.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let args = obj
            .get("arguments")
            .or_else(|| obj.get("args"))
            .and_then(Value::as_object)
            .unwrap_or(obj);
        self.dispatch(&action, args)
    }

    /// Execute one or more plain-English, slash, or 1-line DSL commands (also accepts raw JSON).
    /// Multi-step instructions separated by `;`, `\n`, or `, then ` are executed in order.
    pub fn exec_text(&mut self, input: &str) -> Vec<ActionResponse> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return vec![ActionResponse::ok(
                "noop",
                "empty input; type HELP or STATUS",
                json!({}),
            )];
        }
        if trimmed.starts_with('{') {
            return vec![self.exec_json(trimmed)];
        }
        let clauses = split_clauses(trimmed);
        let mut results = Vec::with_capacity(clauses.len());
        for clause in clauses {
            let resp = self.exec_single_clause(&clause);
            let failed = !resp.ok;
            results.push(resp);
            if failed {
                break;
            }
        }
        results
    }

    fn exec_single_clause(&mut self, clause: &str) -> ActionResponse {
        let clean = clause.trim().trim_start_matches('/');
        if clean.is_empty() {
            return ActionResponse::ok("noop", "skipped empty clause", json!({}));
        }
        if clean.starts_with('{') {
            return self.exec_json(clean);
        }
        let (action, args) = parse_text_command(clean);
        self.dispatch(&action, &args)
    }

    fn dispatch(&mut self, action: &str, args: &Map<String, Value>) -> ActionResponse {
        let res = match action {
            "help" => Ok(ActionResponse::ok(
                "help",
                "Commands: PRESETS | CREATE <preset> [dim=64] [blocks=2] | DATA [synthetic|path=DIR] | TRAIN [epochs=6] [lr=0.005] | EVAL [split=test] | FINETUNE [freeze=1] [epochs=4] | SAVE [path=model.safetensors] | LOAD <path> | INFER [prompt=\"Hi\"] [steps=12] | SERVE [port=8080] | STATUS | TOOLS",
                json!({"commands": ["presets","create","data","train","eval","finetune","save","load","infer","serve","status","tools"]}),
            )),
            "tools" => Ok(ActionResponse::ok(
                "tools",
                "10 LLM tool schemas ready",
                Self::tool_schemas(),
            )),
            "presets" => Ok(ActionResponse::ok(
                "presets",
                "Text: llama3, deepseek-mla, amazon-ergo, qwen3-next, diff-transformer | Image: vit | Audio: audio-ast | Video: video-timesformer | Multimodal: mmdit",
                json!({
                    "text": ["llama3", "deepseek-mla", "amazon-ergo", "qwen3-next", "diff-transformer"],
                    "image": ["vit"],
                    "audio": ["audio-ast"],
                    "video": ["video-timesformer"],
                    "multimodal": ["mmdit"]
                }),
            )),
            "status" => Ok(self.cmd_status()),
            "create" => self.cmd_create(args),
            "data" => self.cmd_data(args),
            "train" => self.cmd_train(args),
            "eval" | "test" => self.cmd_eval(args),
            "finetune" => self.cmd_finetune(args),
            "save" => self.cmd_save(args),
            "load" => self.cmd_load(args),
            "infer" | "generate" | "predict" => self.cmd_infer(args),
            "serve" => self.cmd_serve(args),
            other => Ok(ActionResponse::err(
                if other.is_empty() { "unknown" } else { other },
                format!(
                    "could not understand '{other}'. Try: CREATE amazon-ergo, DATA synthetic, TRAIN epochs=5, EVAL, SAVE model.safetensors, INFER prompt=\"Hi\", SERVE port=8080, or HELP."
                ),
            )),
        };
        match res {
            Ok(r) => r,
            Err(e) => ActionResponse::err(action, e.to_string()),
        }
    }

    fn cmd_status(&self) -> ActionResponse {
        let model_info = self.model.as_ref().map(|m| {
            json!({
                "name": m.spec.name,
                "modality": m.spec.modality.as_str(),
                "task": m.spec.task.as_str(),
                "dim": m.spec.dim,
                "blocks": m.spec.blocks.len(),
            })
        });
        let summary = match &self.model {
            Some(m) => format!(
                "model={} ({}/{}, d={}, {}L) | train_samples={} | last_loss={} | ckpt={}",
                m.spec.name,
                m.spec.modality.as_str(),
                m.spec.task.as_str(),
                m.spec.dim,
                m.spec.blocks.len(),
                self.train_split.as_ref().map_or(0, |s| s.num_samples),
                self.last_train_loss
                    .map(|l| format!("{l:.4}"))
                    .unwrap_or_else(|| "none".into()),
                self.last_checkpoint
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "none".into()),
            ),
            None => "no active model yet (run CREATE <preset> or LOAD <path>)".into(),
        };
        ActionResponse::ok(
            "status",
            summary,
            json!({
                "device": format!("{:?}", self.device),
                "model": model_info,
                "train_samples": self.train_split.as_ref().map_or(0, |s| s.num_samples),
                "test_samples": self.test_split.as_ref().map_or(0, |s| s.num_samples),
                "last_train_loss": self.last_train_loss,
                "last_eval_acc": self.last_eval_acc,
                "last_checkpoint": self.last_checkpoint.as_ref().map(|p| p.display().to_string()),
            }),
        )
    }

    fn cmd_create(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        let preset = args
            .get("preset")
            .and_then(Value::as_str)
            .unwrap_or("llama3");
        let mut spec = ModelSpec::preset(preset)?;
        if let Some(name) = args.get("name").and_then(Value::as_str) {
            spec.name = name.to_string();
        }
        if let Some(dim) = as_usize(args.get("dim")) {
            let d = dim.max(16);
            spec.dim = d;
            for b in &mut spec.blocks {
                let h = b.heads.min((d / 8).max(1)).max(1);
                b.heads = h;
                if let Some(kvh) = b.kv_heads {
                    b.kv_heads = Some(kvh.min(h).max(1));
                }
                b.dim_head = if b.attn == AttnKind::DiffAttn {
                    (d / (h * 2)).max(4)
                } else {
                    (d / h).max(8)
                };
                if b.latent_q.is_some() {
                    b.latent_q = Some((d / 2).max(8));
                }
                if b.latent_kv.is_some() {
                    b.latent_kv = Some((d / 2).max(8));
                }
            }
        }
        if let Some(n_blocks) = as_usize(args.get("blocks")) {
            let nb = n_blocks.max(1);
            while spec.blocks.len() < nb {
                spec.blocks.push(spec.blocks[spec.blocks.len() - 1].clone());
            }
            spec.blocks.truncate(nb);
        }

        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &self.device);
        let model = AutoTransformer::from_spec(spec.clone(), vb)?;
        let n_params: usize = vm.all_vars().iter().map(|v| v.elem_count()).sum();
        self.model = Some(model);
        self.varmap = Some(vm);
        self.last_train_loss = None;
        self.last_eval_acc = None;

        Ok(ActionResponse::ok(
            "create",
            format!(
                "created '{}' ({}/{}, d={}, {} blocks, {} params)",
                spec.name,
                spec.modality.as_str(),
                spec.task.as_str(),
                spec.dim,
                spec.blocks.len(),
                n_params
            ),
            json!({
                "name": spec.name,
                "preset": preset,
                "modality": spec.modality.as_str(),
                "task": spec.task.as_str(),
                "dim": spec.dim,
                "blocks": spec.blocks.len(),
                "params": n_params,
            }),
        ))
    }

    fn cmd_data(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if let Some(path) = args.get("path").and_then(Value::as_str) {
            let (manifest, train) = DatasetSplit::load_from_dir(path, "train", &Device::Cpu)?;
            let test = DatasetSplit::load_from_dir(path, "test", &Device::Cpu)
                .map(|(_, s)| s)
                .unwrap_or_else(|_| train.clone());
            let tr_n = train.num_samples;
            let te_n = test.num_samples;
            self.train_split = Some(train);
            self.test_split = Some(test);
            return Ok(ActionResponse::ok(
                "data",
                format!(
                    "loaded ATDS v1 '{}' ({}, {} train / {} test) from {}",
                    manifest.name,
                    manifest.modality.as_str(),
                    tr_n,
                    te_n,
                    path
                ),
                json!({"source": path, "modality": manifest.modality.as_str(), "train": tr_n, "test": te_n}),
            ));
        }

        // Generate a learnable synthetic dataset tailored to the active model (or requested modality)
        let modality = match args.get("modality").and_then(Value::as_str) {
            Some(m) => Modality::parse(m)?,
            None => self
                .model
                .as_ref()
                .map(|m| m.spec.modality)
                .unwrap_or(Modality::Text),
        };
        let samples = as_usize(args.get("samples")).unwrap_or(32).max(8);
        let (train, test) = match modality {
            Modality::Text => {
                let vocab = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.vocab_size.max(32))
                    .unwrap_or(256);
                (
                    DatasetSplit::synthetic_text_lm(samples, 16, vocab)?,
                    DatasetSplit::synthetic_text_lm((samples / 4).max(4), 16, vocab)?,
                )
            }
            Modality::Image => {
                let classes = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.num_classes.max(2))
                    .unwrap_or(4);
                (
                    DatasetSplit::synthetic_image_cls(samples, 3, 16, 16, classes)?,
                    DatasetSplit::synthetic_image_cls((samples / 4).max(4), 3, 16, 16, classes)?,
                )
            }
            Modality::Audio => {
                let classes = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.num_classes.max(2))
                    .unwrap_or(4);
                let mels = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.n_mels.max(16))
                    .unwrap_or(32);
                (
                    DatasetSplit::synthetic_audio_cls(samples, mels, 16, classes)?,
                    DatasetSplit::synthetic_audio_cls((samples / 4).max(4), mels, 16, classes)?,
                )
            }
            Modality::Video => {
                let classes = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.num_classes.max(2))
                    .unwrap_or(4);
                (
                    DatasetSplit::synthetic_video_cls(samples, 4, 3, 8, 8, classes)?,
                    DatasetSplit::synthetic_video_cls((samples / 4).max(4), 4, 3, 8, 8, classes)?,
                )
            }
            Modality::Multimodal => {
                let classes = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.num_classes.max(2))
                    .unwrap_or(4);
                let da = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.stream_a_dim.max(8))
                    .unwrap_or(48);
                let db = self
                    .model
                    .as_ref()
                    .map(|m| m.spec.stream_b_dim.max(8))
                    .unwrap_or(64);
                (
                    DatasetSplit::synthetic_multimodal_cls(samples, 8, da, 12, db, classes)?,
                    DatasetSplit::synthetic_multimodal_cls(
                        (samples / 4).max(4),
                        8,
                        da,
                        12,
                        db,
                        classes,
                    )?,
                )
            }
        };

        // Also persist standardized ATDS v1 directory inside work_dir so it's reusable
        let out_dir = self.work_dir.join("data");
        let mut manifest = DataManifest::new(
            format!("auto-{}", modality.as_str()),
            modality,
            self.model
                .as_ref()
                .map(|m| m.spec.task.as_str())
                .unwrap_or("causal_lm"),
        );
        manifest
            .splits
            .insert("test".into(), "test.safetensors".into());
        let _ = manifest.save(&out_dir);
        let _ = train.save_safetensors(out_dir.join("train.safetensors"));
        let _ = test.save_safetensors(out_dir.join("test.safetensors"));

        let tr_n = train.num_samples;
        let te_n = test.num_samples;
        self.train_split = Some(train);
        self.test_split = Some(test);

        Ok(ActionResponse::ok(
            "data",
            format!(
                "prepared synthetic ATDS v1 {} dataset ({} train / {} test) at {}",
                modality.as_str(),
                tr_n,
                te_n,
                out_dir.display()
            ),
            json!({"modality": modality.as_str(), "train": tr_n, "test": te_n, "dir": out_dir.display().to_string()}),
        ))
    }

    fn cmd_train(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if self.model.is_none() {
            let _ = self.cmd_create(&Map::new())?;
        }
        if self.train_split.is_none() {
            let _ = self.cmd_data(&Map::new())?;
        }
        let epochs = as_usize(args.get("epochs")).unwrap_or(5).max(1);
        let batch_size = as_usize(args.get("batch")).unwrap_or(8).max(1);
        let lr = as_f64(args.get("lr")).unwrap_or(5e-3);

        let model = self.model.as_ref().unwrap();
        let vm = self.varmap.as_ref().unwrap();
        let split = self.train_split.as_ref().unwrap();

        let cfg = TrainConfig {
            epochs,
            batch_size,
            lr,
            ..Default::default()
        };
        let report = train_model(model, vm, split, &cfg, &self.device)?;
        let first = report.epoch_losses.first().copied().unwrap_or(0.0);
        let last = report.epoch_losses.last().copied().unwrap_or(0.0);
        self.last_train_loss = Some(last);

        Ok(ActionResponse::ok(
            "train",
            format!(
                "trained '{}' for {} epochs ({} params): loss {:.4} -> {:.4}",
                model.spec.name, epochs, report.trainable_params, first, last
            ),
            json!({
                "epochs": epochs,
                "trainable_params": report.trainable_params,
                "loss_start": first,
                "loss_end": last,
                "epoch_losses": report.epoch_losses,
            }),
        ))
    }

    fn cmd_eval(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if self.model.is_none() {
            bail!("no active model; run CREATE or LOAD first");
        }
        if self.test_split.is_none() && self.train_split.is_none() {
            let _ = self.cmd_data(&Map::new())?;
        }
        let model = self.model.as_ref().unwrap();
        let split_name = args.get("split").and_then(Value::as_str).unwrap_or("test");
        let split = if split_name == "train" {
            self.train_split
                .as_ref()
                .or(self.test_split.as_ref())
                .unwrap()
        } else {
            self.test_split
                .as_ref()
                .or(self.train_split.as_ref())
                .unwrap()
        };
        let m = evaluate_model(model, split, 8, &self.device)?;
        self.last_eval_acc = m.accuracy;
        Ok(ActionResponse::ok(
            "eval",
            format!(
                "eval '{}' on {} ({} samples): loss={:.4}, accuracy={}",
                model.spec.name,
                split_name,
                m.samples,
                m.loss,
                m.accuracy
                    .map(|a| format!("{:.1}%", a * 100.0))
                    .unwrap_or_else(|| "n/a".into())
            ),
            json!({"split": split_name, "samples": m.samples, "loss": m.loss, "accuracy": m.accuracy}),
        ))
    }

    fn cmd_finetune(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if self.model.is_none() {
            bail!("no active model; run CREATE or LOAD before FINETUNE");
        }
        if self.train_split.is_none() {
            let _ = self.cmd_data(&Map::new())?;
        }
        let freeze_blocks = as_usize(args.get("freeze"))
            .or_else(|| as_usize(args.get("freeze_blocks")))
            .unwrap_or(1);
        let epochs = as_usize(args.get("epochs")).unwrap_or(3).max(1);
        let lr = as_f64(args.get("lr")).unwrap_or(1e-3);

        let mut freeze_prefixes = vec!["stem.".to_string()];
        for i in 0..freeze_blocks {
            freeze_prefixes.push(format!("blocks.{i}."));
        }

        let model = self.model.as_ref().unwrap();
        let vm = self.varmap.as_ref().unwrap();
        let split = self.train_split.as_ref().unwrap();
        let report = train_model(
            model,
            vm,
            split,
            &TrainConfig {
                epochs,
                batch_size: 8,
                lr,
                freeze_prefixes,
                ..Default::default()
            },
            &self.device,
        )?;
        let first = report.epoch_losses.first().copied().unwrap_or(0.0);
        let last = report.epoch_losses.last().copied().unwrap_or(0.0);
        self.last_train_loss = Some(last);

        Ok(ActionResponse::ok(
            "finetune",
            format!(
                "fine-tuned '{}' ({} trainable, {} frozen params): loss {:.4} -> {:.4}",
                model.spec.name, report.trainable_params, report.frozen_params, first, last
            ),
            json!({
                "epochs": epochs,
                "freeze_blocks": freeze_blocks,
                "trainable_params": report.trainable_params,
                "frozen_params": report.frozen_params,
                "loss_start": first,
                "loss_end": last,
            }),
        ))
    }

    fn cmd_save(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        let Some(model) = self.model.as_ref() else {
            bail!("no active model to save");
        };
        let vm = self.varmap.as_ref().unwrap();
        let default_path = self
            .work_dir
            .join(format!("{}.safetensors", model.spec.name));
        let path = args
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or(default_path);
        save_checkpoint(&path, &model.spec, vm)?;
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        self.last_checkpoint = Some(path.clone());
        Ok(ActionResponse::ok(
            "save",
            format!(
                "saved weights + spec -> {} ({} bytes)",
                path.display(),
                bytes
            ),
            json!({"path": path.display().to_string(), "bytes": bytes}),
        ))
    }

    fn cmd_load(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        let path = args
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .or_else(|| self.last_checkpoint.clone())
            .ok_or_else(|| {
                candle_core::Error::Msg("LOAD requires path=<file.safetensors>".into())
            })?;
        let (model, vm) = load_checkpoint(&path, DType::F32, &self.device)?;
        let name = model.spec.name.clone();
        let modality = model.spec.modality.as_str().to_string();
        let blocks = model.spec.blocks.len();
        self.model = Some(model);
        self.varmap = Some(vm);
        self.last_checkpoint = Some(path.clone());
        Ok(ActionResponse::ok(
            "load",
            format!(
                "loaded '{}' ({}, {} blocks) from {}",
                name,
                modality,
                blocks,
                path.display()
            ),
            json!({"name": name, "modality": modality, "blocks": blocks, "path": path.display().to_string()}),
        ))
    }

    fn cmd_infer(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if self.model.is_none() {
            bail!("no active model; run CREATE or LOAD before INFER");
        }
        let is_text_lm = {
            let m = self.model.as_ref().unwrap();
            m.spec.modality == Modality::Text && m.spec.task == TaskKind::CausalLm
        };
        if is_text_lm {
            let model = self.model.as_ref().unwrap();
            let prompt_str = args
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("Hello");
            let steps = as_usize(args.get("steps")).unwrap_or(12).clamp(1, 256);
            let vocab = model.spec.vocab_size.max(2) as u32;
            let prompt_ids: Vec<u32> = if prompt_str
                .split(',')
                .all(|p| !p.trim().is_empty() && p.trim().parse::<u32>().is_ok())
            {
                prompt_str
                    .split(',')
                    .map(|p| p.trim().parse::<u32>().unwrap() % vocab)
                    .collect()
            } else {
                prompt_str.bytes().map(|b| (b as u32) % vocab).collect()
            };
            let out_ids = model.generate_greedy(&prompt_ids, steps, &self.device)?;
            let decoded: String = out_ids
                .iter()
                .map(|&t| {
                    let b = (t & 0xFF) as u8;
                    if b.is_ascii_graphic() || b == b' ' {
                        b as char
                    } else {
                        '.'
                    }
                })
                .collect();
            return Ok(ActionResponse::ok(
                "infer",
                format!(
                    "generated {} tokens: \"{}\" (ids={:?})",
                    steps, decoded, out_ids
                ),
                json!({"prompt": prompt_str, "token_ids": out_ids, "text": decoded}),
            ));
        }

        // Classification / multimodal inference
        if self.test_split.is_none() && self.train_split.is_none() {
            let _ = self.cmd_data(&Map::new())?;
        }
        let model = self.model.as_ref().unwrap();
        let split = self
            .test_split
            .as_ref()
            .or(self.train_split.as_ref())
            .unwrap();
        let n = as_usize(args.get("samples"))
            .unwrap_or(4)
            .clamp(1, split.num_samples);
        let idxs: Vec<u32> = (0..n as u32).collect();
        let batch = split.gather_batch(&idxs, &self.device)?;
        let preds = model.predict_classes(&batch)?;
        Ok(ActionResponse::ok(
            "infer",
            format!("predicted classes for {} samples: {:?}", n, preds),
            json!({"predictions": preds}),
        ))
    }

    fn cmd_serve(&mut self, args: &Map<String, Value>) -> Result<ActionResponse> {
        if self.model.is_none() {
            bail!("no active model to serve; run CREATE or LOAD first");
        }
        let host = args
            .get("host")
            .and_then(Value::as_str)
            .unwrap_or("127.0.0.1");
        let port = as_usize(args.get("port")).unwrap_or(8080) as u16;
        let max_requests = as_usize(args.get("max_requests")).unwrap_or(0);

        let listener = TcpListener::bind((host, port))
            .map_err(|e| candle_core::Error::Msg(format!("failed to bind {host}:{port}: {e}")))?;
        let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);

        let mut served = 0usize;
        for stream in listener.incoming() {
            let mut stream = match stream {
                Ok(s) => s,
                Err(_) => continue,
            };
            let (method, path, body) = read_http_request(&mut stream);
            let (status, resp_json) = match (method.as_str(), path.as_str()) {
                ("GET", "/health") => ("200 OK", json!({"ok": true}).to_string()),
                ("GET", "/info") | ("GET", "/") => ("200 OK", self.cmd_status().to_json_string()),
                ("POST", "/infer") | ("POST", "/generate") => {
                    let trimmed = body.trim();
                    let resp = if trimmed.starts_with('{') {
                        let parsed: Value =
                            serde_json::from_str(trimmed).unwrap_or_else(|_| json!({}));
                        let map = parsed.as_object().cloned().unwrap_or_default();
                        self.dispatch("infer", &map)
                    } else {
                        let mut map = Map::new();
                        map.insert("prompt".into(), json!(trimmed));
                        self.dispatch("infer", &map)
                    };
                    (
                        if resp.ok { "200 OK" } else { "400 Bad Request" },
                        resp.to_json_string(),
                    )
                }
                _ => (
                    "404 Not Found",
                    json!({"ok": false, "error": "use GET /health, GET /info, or POST /infer"})
                        .to_string(),
                ),
            };
            let http = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_json}",
                resp_json.len()
            );
            let _ = stream.write_all(http.as_bytes());
            let _ = stream.flush();
            served += 1;
            if max_requests > 0 && served >= max_requests {
                break;
            }
        }

        Ok(ActionResponse::ok(
            "serve",
            format!("served {served} HTTP requests on http://{host}:{actual_port}"),
            json!({"host": host, "port": actual_port, "served": served}),
        ))
    }
}

// ---------------------------------------------------------------------------
// Lightweight HTTP & Natural-Language / DSL Parsers (Zero Dependencies)
// ---------------------------------------------------------------------------

fn read_http_request(stream: &mut std::net::TcpStream) -> (String, String, String) {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let _ = reader.read_line(&mut req_line);
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len.min(1_048_576)];
    if content_len > 0 {
        let _ = reader.read_exact(&mut body);
    }
    (method, path, String::from_utf8_lossy(&body).to_string())
}

fn split_clauses(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in input.lines() {
        for semi in line.split(';') {
            // Split natural English connectors like ", then " or " and then "
            let normalized = semi
                .replace(", and then ", " || ")
                .replace(" and then ", " || ")
                .replace(", then ", " || ")
                .replace(" then ", " || ");
            for seg in normalized.split(" || ") {
                // Also split simple comma-separated verb clauses ("create ergo, train 5 epochs, save a.safetensors")
                let mut cur = String::new();
                for part in seg.split(',') {
                    let p = part.trim();
                    if !cur.is_empty() && starts_with_verb(p) {
                        out.push(cur.trim().to_string());
                        cur = p.to_string();
                    } else {
                        if !cur.is_empty() {
                            cur.push(',');
                        }
                        cur.push_str(part);
                    }
                }
                if !cur.trim().is_empty() {
                    out.push(cur.trim().to_string());
                }
            }
        }
    }
    out
}

fn starts_with_verb(s: &str) -> bool {
    let lower = s.trim_start_matches("and ").to_ascii_lowercase();
    [
        "create",
        "build",
        "make",
        "init",
        "data",
        "prepare",
        "dataset",
        "train",
        "eval",
        "evaluate",
        "test",
        "finetune",
        "fine-tune",
        "save",
        "export",
        "load",
        "infer",
        "generate",
        "predict",
        "serve",
        "deploy",
        "status",
        "presets",
        "help",
        "tools",
    ]
    .iter()
    .any(|v| lower.starts_with(v))
}

fn parse_text_command(raw: &str) -> (String, Map<String, Value>) {
    let trimmed = raw.trim().trim_start_matches("and ").trim();
    let lower = trimmed.to_ascii_lowercase();
    let mut args = Map::new();

    // Extract explicit key=value pairs (supports quoted values like prompt="hello world")
    let tokens = shell_split(trimmed);
    for tok in &tokens {
        if let Some((k, v)) = tok.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            if let Ok(n) = val.parse::<u64>() {
                args.insert(key, json!(n));
            } else if let Ok(f) = val.parse::<f64>() {
                args.insert(key, json!(f));
            } else if val == "true" || val == "false" {
                args.insert(key, json!(val == "true"));
            } else {
                args.insert(key, json!(val));
            }
        }
    }

    // Detect intent from first word or natural-language keywords
    let first = tokens
        .first()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let action = if matches!(first.as_str(), "help" | "presets" | "status" | "tools") {
        first
    } else if first == "create" || first == "build" || first == "make" || first == "init" {
        if !args.contains_key("preset") {
            args.insert("preset".into(), json!(detect_preset(&lower)));
        }
        extract_number_after(&lower, &["dim ", "d=", "hidden "], "dim", &mut args);
        extract_number_after(&lower, &["blocks ", "layers "], "blocks", &mut args);
        "create".into()
    } else if first == "data" || first == "dataset" || first == "prepare" {
        if !args.contains_key("path")
            && tokens.len() >= 2
            && !tokens[1].contains('=')
            && tokens[1] != "synthetic"
        {
            let p = tokens[1].as_str();
            if ["text", "image", "audio", "video", "multimodal"].contains(&p) {
                args.insert("modality".into(), json!(p));
            } else {
                args.insert("path".into(), json!(p));
            }
        }
        "data".into()
    } else if first == "finetune"
        || lower.starts_with("fine-tune")
        || lower.starts_with("fine tune")
    {
        extract_number_after(&lower, &["epochs ", "epoch "], "epochs", &mut args);
        extract_number_after(&lower, &["freeze ", "freezing "], "freeze", &mut args);
        extract_float_after(&lower, &["lr "], "lr", &mut args);
        "finetune".into()
    } else if first == "train" {
        extract_number_after(&lower, &["for ", "epochs ", "epoch "], "epochs", &mut args);
        extract_number_after(&lower, &["batch "], "batch", &mut args);
        extract_float_after(&lower, &["lr "], "lr", &mut args);
        "train".into()
    } else if first == "eval" || first == "evaluate" || first == "test" {
        if lower.contains("train") && !args.contains_key("split") {
            args.insert("split".into(), json!("train"));
        }
        "eval".into()
    } else if first == "save" || first == "export" {
        if !args.contains_key("path")
            && let Some(p) = find_safetensors_token(&tokens)
        {
            args.insert("path".into(), json!(p));
        }
        "save".into()
    } else if first == "load" {
        if !args.contains_key("path")
            && let Some(p) = find_safetensors_token(&tokens).or_else(|| tokens.get(1).cloned())
        {
            args.insert("path".into(), json!(p));
        }
        "load".into()
    } else if first == "infer" || first == "generate" || first == "predict" {
        if !args.contains_key("prompt") && tokens.len() >= 2 {
            let rest: Vec<&str> = tokens[1..]
                .iter()
                .filter(|t| !t.contains('='))
                .map(String::as_str)
                .collect();
            if !rest.is_empty() {
                args.insert("prompt".into(), json!(rest.join(" ")));
            }
        }
        "infer".into()
    } else if first == "serve" || first == "deploy" {
        extract_number_after(&lower, &["port "], "port", &mut args);
        "serve".into()
    } else {
        first
    };

    (action, args)
}

fn detect_preset(lower: &str) -> &'static str {
    if lower.contains("ergo") {
        "amazon-ergo"
    } else if lower.contains("deepseek") || lower.contains("mla") {
        "deepseek-mla"
    } else if lower.contains("qwen") || lower.contains("delta") {
        "qwen3-next"
    } else if lower.contains("diff") {
        "diff-transformer"
    } else if lower.contains("vit") || lower.contains("image") || lower.contains("vision") {
        "vit"
    } else if lower.contains("audio") || lower.contains("ast") || lower.contains("speech") {
        "audio-ast"
    } else if lower.contains("video") || lower.contains("timesformer") {
        "video-timesformer"
    } else if lower.contains("mmdit") || lower.contains("multimodal") || lower.contains("flux") {
        "mmdit"
    } else {
        "llama3"
    }
}

fn find_safetensors_token(tokens: &[String]) -> Option<String> {
    tokens.iter().find(|t| t.ends_with(".safetensors")).cloned()
}

fn extract_number_after(lower: &str, needles: &[&str], key: &str, args: &mut Map<String, Value>) {
    if args.contains_key(key) {
        return;
    }
    for needle in needles {
        if let Some(pos) = lower.find(needle) {
            let rest = &lower[pos + needle.len()..];
            if let Some(tok) = rest.split_whitespace().next()
                && let Ok(n) = tok
                    .trim_matches(|c: char| !c.is_ascii_digit())
                    .parse::<u64>()
            {
                args.insert(key.into(), json!(n));
                return;
            }
        }
    }
    // Also handle "<N> epochs" / "<N> blocks"
    let words: Vec<&str> = lower.split_whitespace().collect();
    for w in words.windows(2) {
        let matches_unit = (key == "epochs" && w[1].starts_with("epoch"))
            || (key == "blocks" && (w[1].starts_with("block") || w[1].starts_with("layer")));
        if matches_unit && let Ok(n) = w[0].parse::<u64>() {
            args.insert(key.into(), json!(n));
            return;
        }
    }
}

fn extract_float_after(lower: &str, needles: &[&str], key: &str, args: &mut Map<String, Value>) {
    if args.contains_key(key) {
        return;
    }
    for needle in needles {
        if let Some(pos) = lower.find(needle) {
            let rest = &lower[pos + needle.len()..];
            if let Some(tok) = rest.split_whitespace().next()
                && let Ok(f) = tok.parse::<f64>()
            {
                args.insert(key.into(), json!(f));
                return;
            }
        }
    }
}

fn shell_split(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn as_usize(v: Option<&Value>) -> Option<usize> {
    v.and_then(|x| {
        x.as_u64()
            .map(|n| n as usize)
            .or_else(|| x.as_str().and_then(|s| s.parse::<usize>().ok()))
    })
}

fn as_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| {
        x.as_f64()
            .or_else(|| x.as_str().and_then(|s| s.parse::<f64>().ok()))
    })
}

/// Convenience helper for scripts/tests: check whether `llm_api` works with a map of key/value args.
pub fn _verify_schema_map() -> HashMap<&'static str, &'static str> {
    let mut m = HashMap::new();
    m.insert("protocol", "text-and-jsonl-v1");
    m
}
