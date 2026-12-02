#!/usr/bin/env python3
"""Zero-Code Local CPU LLM Controller for attention-rs.

Lets any small local LLM running on CPU (0.5B-3B params via Ollama, llama.cpp, LM Studio,
or HuggingFace transformers on CPU / free Google Colab) control `attention-rs` purely via
text: create models, prepare data, train, evaluate, fine-tune, save `.safetensors` weights,
run inference, and launch an HTTP serving endpoint — without writing a line of code.

Examples:
    # 1. With Ollama on your laptop CPU (e.g. Qwen2.5 0.5B or 1.5B, Llama 3.2 1B):
    python3 python/auto_transformer/local_llm_agent.py --backend ollama --model qwen2.5:1.5b

    # 2. With llama.cpp server / LM Studio (OpenAI-compatible endpoint):
    python3 python/auto_transformer/local_llm_agent.py --backend openai --base-url http://127.0.0.1:8080/v1 --model local

    # 3. On free CPU-only Google Colab using HuggingFace transformers (no Ollama needed):
    python3 python/auto_transformer/local_llm_agent.py --backend hf --model Qwen/Qwen2.5-0.5B-Instruct

    # 4. Zero-download offline mode (uses attention-rs's built-in Rust NL parser directly):
    python3 python/auto_transformer/local_llm_agent.py --backend builtin --once \
        "create amazon ergo dim=64 blocks=2, train 5 epochs, test it, save weights to work/ergo.safetensors"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import List, Optional

# Ultra-compact system prompt (< 220 tokens) engineered for 0.5B-3B CPU LLMs.
SYSTEM_PROMPT = """You translate user requests into 1-line commands for the attention-rs Rust engine.
Output ONLY commands (one per line), no markdown fences, no explanations.

Available commands:
PRESETS
CREATE <preset> dim=<int> blocks=<int>
  presets: amazon-ergo, llama3, deepseek-mla, qwen3-next, diff-transformer, vit, audio-ast, video-timesformer, mmdit
DATA synthetic
DATA path=<dir>
TRAIN epochs=<int> batch=<int> lr=<float>
EVAL split=test
FINETUNE freeze=<int> epochs=<int> lr=<float>
SAVE path=<file.safetensors>
LOAD path=<file.safetensors>
INFER prompt="<text>" steps=<int>
SERVE port=<int>
STATUS

Example user: "build an amazon ergo model, train 6 epochs, test it, save to work/ergo.safetensors"
Example output:
CREATE amazon-ergo dim=64 blocks=2
DATA synthetic
TRAIN epochs=6 batch=8 lr=0.005
EVAL split=test
SAVE path=work/ergo.safetensors
"""

VALID_PREFIXES = (
    "PRESETS",
    "CREATE",
    "DATA",
    "TRAIN",
    "EVAL",
    "FINETUNE",
    "SAVE",
    "LOAD",
    "INFER",
    "SERVE",
    "STATUS",
    "HELP",
    "TOOLS",
    "{",
)


def extract_commands(raw_llm_output: str) -> List[str]:
    """Cleanly extract executable command lines even if a tiny 0.5B LLM adds markdown or chat fluff."""
    cmds: List[str] = []
    for line in raw_llm_output.splitlines():
        s = line.strip().strip("`").lstrip("-*•0123456789.) ").strip()
        if not s:
            continue
        upper = s.upper()
        if any(upper.startswith(p) for p in VALID_PREFIXES):
            cmds.append(s)
    return cmds


def call_ollama(prompt: str, model: str, base_url: str) -> str:
    url = base_url.rstrip("/") + "/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 160},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("message", {}).get("content", "")


def call_openai_compat(prompt: str, model: str, base_url: str, api_key: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 160,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


class HfCpuPlanner:
    """Runs a tiny instruction-tuned model (e.g. Qwen/Qwen2.5-0.5B-Instruct) purely on CPU."""

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[HF CPU] Loading {model_id} on CPU...")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
        self.model.eval()
        self.torch = torch

    def plan(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok([text], return_tensors="pt")
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1] :]
        return self.tok.decode(gen, skip_special_tokens=True)


class RustAgentBridge:
    """Persistent subprocess wrapper around `attention-rs` `examples/llm_agent.rs --json`."""

    def __init__(self, repo_root: Path, work_dir: str, cuda: bool = False) -> None:
        bin_path = repo_root / "target" / "release" / "examples" / "llm_agent"
        if not bin_path.exists():
            build_cmd = ["cargo", "build", "--release", "--example", "llm_agent"]
            if cuda:
                build_cmd += ["--features", "cuda"]
            print("[Rust] Building llm_agent (--release)...")
            subprocess.run(build_cmd, cwd=repo_root, check=True)
        run_cmd = [str(bin_path), "--json", "--work-dir", work_dir]
        if cuda:
            run_cmd.append("--cuda")
        self.proc = subprocess.Popen(
            run_cmd,
            cwd=repo_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, command: str) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(command.replace("\n", " ") + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            return {"ok": False, "action": "bridge", "summary": "Rust llm_agent exited"}
        return json.loads(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def main() -> None:
    p = argparse.ArgumentParser(description="Control attention-rs with a small local CPU LLM (text only).")
    p.add_argument("--backend", choices=["ollama", "openai", "hf", "builtin"], default="builtin")
    p.add_argument("--model", default="qwen2.5:1.5b", help="Model name (Ollama/OpenAI) or HF repo ID")
    p.add_argument("--base-url", default="http://127.0.0.1:11434", help="Ollama or OpenAI-compatible base URL")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--work-dir", default="work")
    p.add_argument("--cuda", action="store_true", help="Run attention-rs training on CUDA GPU if available")
    p.add_argument("--once", default=None, help="Execute one natural-language request and exit")
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    hf_planner: Optional[HfCpuPlanner] = None
    if args.backend == "hf":
        model_id = args.model if "/" in args.model else "Qwen/Qwen2.5-0.5B-Instruct"
        hf_planner = HfCpuPlanner(model_id)

    bridge = RustAgentBridge(repo_root, args.work_dir, cuda=args.cuda)

    def handle_user_text(user_text: str) -> None:
        if args.backend == "builtin":
            cmds = [user_text]
        else:
            if args.backend == "ollama":
                raw = call_ollama(user_text, args.model, args.base_url)
            elif args.backend == "openai":
                raw = call_openai_compat(user_text, args.model, args.base_url, args.api_key)
            else:
                assert hf_planner is not None
                raw = hf_planner.plan(user_text)
            cmds = extract_commands(raw)
            if not cmds:
                # Graceful fallback to Rust's built-in NL parser so tiny models never stall
                cmds = [user_text]
            print(f"[LLM -> Rust] {cmds}")

        for c in cmds:
            resp = bridge.send(c)
            steps = resp.get("steps") if isinstance(resp.get("steps"), list) else [resp]
            for st in steps:
                tag = "OK " if st.get("ok") else "ERR"
                print(f"  [{tag}] {st.get('action')}: {st.get('summary')}")
            if not resp.get("ok"):
                break

    try:
        if args.once:
            handle_user_text(args.once)
            return

        print(f"attention-rs Local LLM Agent (backend={args.backend}, model={args.model})")
        print("Talk in plain English to create, train, test, fine-tune, save, or serve models. Type 'quit' to exit.\n")
        while True:
            try:
                user_text = input("you> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"quit", "exit"}:
                break
            handle_user_text(user_text)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
