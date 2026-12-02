//! Zero-Code Text-Only & Local-LLM Control Binary for `attention-rs`.
//!
//! Run directly by a human typing plain English, OR driven as a subprocess by a small local CPU
//! LLM (Qwen2.5-0.5B/1.5B, Llama-3.2-1B, Gemma-3-1B via Ollama, llama.cpp, or Colab CPU).
//!
//! # Modes
//! ```sh
//! # 1. Interactive plain-English / 1-line DSL shell
//! cargo run --release --example llm_agent
//!
//! # 2. One-shot plain-English pipeline (no code needed!)
//! cargo run --release --example llm_agent -- --exec \
//!   "create amazon ergo dim=64 blocks=2, train for 6 epochs, eval, save work/ergo.safetensors, infer prompt=Attention"
//!
//! # 3. Line-delimited JSON mode for local LLM tool-calling loops
//! cargo run --release --example llm_agent -- --json
//!
//! # 4. Print OpenAI/Ollama/MCP tool schemas JSON
//! cargo run --release --example llm_agent -- --tools
//! ```

use std::env;
use std::io::{self, BufRead, Write};

use attention_rs::llm_api::LlmSession;
use candle_core::{Device, Result, bail};

fn flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str())
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn pick_device(want_cuda: bool) -> Result<Device> {
    if want_cuda {
        #[cfg(feature = "cuda")]
        return Device::new_cuda(0);
        #[cfg(not(feature = "cuda"))]
        bail!("--cuda requested; rebuild with `--features cuda`");
    }
    Ok(Device::Cpu)
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();

    if has_flag(&args, "--tools") {
        println!(
            "{}",
            serde_json::to_string_pretty(&LlmSession::tool_schemas()).unwrap_or_default()
        );
        return Ok(());
    }

    let json_mode = has_flag(&args, "--json");
    let work_dir = flag(&args, "--work-dir").unwrap_or("work");
    let dev = pick_device(has_flag(&args, "--cuda"))?;
    let mut session = LlmSession::new(dev, work_dir);

    if let Some(cmd) = flag(&args, "--exec") {
        for resp in session.exec_text(cmd) {
            if json_mode {
                println!("{}", resp.to_json_string());
            } else {
                println!("{}", resp.to_compact_text());
            }
            if !resp.ok {
                std::process::exit(1);
            }
        }
        return Ok(());
    }

    if !json_mode {
        println!("attention-rs Text-Only LLM Agent Shell (CPU/GPU ready)");
        println!(
            "Type plain English, 1-line commands (CREATE / DATA / TRAIN / EVAL / FINETUNE / SAVE / LOAD / INFER / SERVE), or JSON."
        );
        println!("Type HELP for commands or QUIT to exit.\n");
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.eq_ignore_ascii_case("quit") || t.eq_ignore_ascii_case("exit") {
            break;
        }
        let responses = session.exec_text(t);
        if json_mode {
            if responses.len() == 1 {
                let _ = writeln!(stdout, "{}", responses[0].to_json_string());
            } else {
                let all_ok = responses.iter().all(|r| r.ok);
                let steps: Vec<serde_json::Value> = responses
                    .iter()
                    .map(|r| serde_json::from_str(&r.to_json_string()).unwrap_or_default())
                    .collect();
                let summary = responses
                    .iter()
                    .map(|r| r.to_compact_text())
                    .collect::<Vec<_>>()
                    .join(" ; ");
                let envelope = serde_json::json!({
                    "ok": all_ok,
                    "action": "batch",
                    "summary": summary,
                    "steps": steps,
                });
                let _ = writeln!(stdout, "{}", envelope);
            }
        } else {
            for resp in responses {
                let _ = writeln!(stdout, "{}", resp.to_compact_text());
            }
        }
        let _ = stdout.flush();
    }
    Ok(())
}
