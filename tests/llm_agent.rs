//! Tests for the LLM-friendly text-only control interface (`src/llm_api.rs`), including
//! plain-English multi-step execution, OpenAI/Ollama JSON tool calls, multimodal creation,
//! checkpoint save/load, and live HTTP model serving.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use attention_rs::llm_api::LlmSession;
use candle_core::{Device, Result};

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("attention_rs_llm_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn plain_english_multistep_create_train_eval_finetune_save_load_infer() -> Result<()> {
    let dir = tmp_dir("english");
    let ckpt = dir.join("ergo.safetensors");
    let mut sess = LlmSession::new(Device::Cpu, &dir);

    let pipeline = format!(
        "create amazon ergo dim=32 blocks=2, train for 5 epochs, test it, fine-tune freezing 1 block for 2 epochs, save weights to {}, infer prompt=\"Hello\" steps=4",
        ckpt.display()
    );
    let results = sess.exec_text(&pipeline);
    assert_eq!(results.len(), 6, "expected 6 steps, got: {results:?}");
    for r in &results {
        assert!(r.ok, "step failed: {}", r.to_compact_text());
    }
    assert!(ckpt.exists(), "checkpoint file should be created");

    // Verify fresh session can LOAD and INFER with text only
    let mut sess2 = LlmSession::new(Device::Cpu, &dir);
    let loaded = sess2.exec_text(&format!(
        "LOAD {}; INFER prompt=\"Test\" steps=4",
        ckpt.display()
    ));
    assert_eq!(loaded.len(), 2);
    assert!(loaded[0].ok && loaded[1].ok);
    assert!(loaded[1].data.get("token_ids").is_some());

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn json_tool_calling_and_multimodal_vision() -> Result<()> {
    let dir = tmp_dir("json_tools");
    let mut sess = LlmSession::new(Device::Cpu, &dir);

    // OpenAI / Ollama nested function-calling format
    let r1 =
        sess.exec_json(r#"{"name":"create","arguments":{"preset":"vit","dim":32,"blocks":1}}"#);
    assert!(r1.ok, "{}", r1.to_compact_text());

    // Flat minimal JSON format (friendly for 0.5B-1.5B local models)
    let r2 = sess.exec_json(r#"{"action":"train","epochs":4,"batch":8,"lr":0.008}"#);
    assert!(r2.ok, "{}", r2.to_compact_text());
    let loss_start = r2.data["loss_start"].as_f64().unwrap();
    let loss_end = r2.data["loss_end"].as_f64().unwrap();
    assert!(
        loss_end < loss_start,
        "loss should decrease: {loss_start} -> {loss_end}"
    );

    let r3 = sess.exec_json(r#"{"action":"infer","samples":3}"#);
    assert!(r3.ok, "{}", r3.to_compact_text());
    assert_eq!(r3.data["predictions"].as_array().unwrap().len(), 3);

    // Tool schemas list must be compact and non-empty
    let schemas = LlmSession::tool_schemas();
    assert!(schemas.as_array().unwrap().len() >= 10);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn text_only_http_serve_health_and_infer() -> Result<()> {
    let dir = tmp_dir("serve");
    // Find a free ephemeral port
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    let dir_clone = dir.clone();
    let handle = thread::spawn(move || {
        let mut sess = LlmSession::new(Device::Cpu, &dir_clone);
        let res = sess.exec_text(&format!(
            "CREATE llama3 dim=32 blocks=1; SERVE port={port} max_requests=2"
        ));
        assert!(res.iter().all(|r| r.ok), "serve failed: {res:?}");
    });

    // Wait briefly for server socket to bind
    let mut stream = None;
    for _ in 0..40 {
        if let Ok(s) = TcpStream::connect(("127.0.0.1", port)) {
            stream = Some(s);
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let mut s1 = stream.expect("server did not start in time");
    s1.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut resp1 = String::new();
    s1.read_to_string(&mut resp1).unwrap();
    assert!(
        resp1.contains("200 OK") && resp1.contains("\"ok\":true"),
        "resp1={resp1}"
    );

    let mut s2 = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let body = r#"{"prompt":"Hi","steps":3}"#;
    let req2 = format!(
        "POST /infer HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    s2.write_all(req2.as_bytes()).unwrap();
    let mut resp2 = String::new();
    s2.read_to_string(&mut resp2).unwrap();
    assert!(
        resp2.contains("200 OK") && resp2.contains("\"token_ids\""),
        "resp2={resp2}"
    );

    handle.join().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
