#!/usr/bin/env python3
"""AutoTransformer Data Standard (ATDS v1) — universal data preparation template.

Converts raw Text, Image, Audio, Video, or Multimodal datasets into the standardized
ATDS v1 directory layout (`manifest.json` + `train.safetensors` / `val.safetensors` /
`test.safetensors`) that loads directly in Rust (`attention_rs::dataset::DatasetSplit`)
on Google Colab, local machines, or production servers.

Examples:
    # 1. Text Causal LM from any .txt file (byte-level or custom tokenizer):
    python prepare_data.py text --input corpus.txt --seq-len 128 --out data/text_lm

    # 2. Image classification from a class-subfolder directory (data/cat/*.jpg, data/dog/*.jpg):
    python prepare_data.py image --input images_dir/ --size 64 --out data/images

    # 3. Audio classification from a class-subfolder directory of .wav files (log-mel spectrograms):
    python prepare_data.py audio --input wav_dir/ --n-mels 64 --frames 64 --out data/audio

    # 4. Video classification from .npy clips or synthetic demo:
    python prepare_data.py video --synthetic --out data/video

    # 5. Multimodal dual-stream pairs from .npz (`stream_a`, `stream_b`, `labels`) or synthetic demo:
    python prepare_data.py multimodal --synthetic --out data/multimodal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from safetensors.numpy import save_file

ATDS_SCHEMA = "atds-v1"


def write_atds(
    out_dir: str | Path,
    name: str,
    modality: str,
    task: str,
    splits: Dict[str, Dict[str, np.ndarray]],
    *,
    num_classes: Optional[int] = None,
    vocab_size: Optional[int] = None,
    extra: Optional[dict] = None,
) -> Path:
    """Write a validated ATDS v1 dataset directory (manifest.json + *.safetensors)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_files: Dict[str, str] = {}
    for split_name, tensors in splits.items():
        fname = f"{split_name}.safetensors"
        clean = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
        save_file(clean, str(out / fname), metadata={"schema": ATDS_SCHEMA, "modality": modality})
        split_files[split_name] = fname

    manifest: dict = {
        "schema": ATDS_SCHEMA,
        "name": name,
        "modality": modality,
        "task": task,
        "splits": split_files,
    }
    if num_classes is not None:
        manifest["num_classes"] = int(num_classes)
    if vocab_size is not None:
        manifest["vocab_size"] = int(vocab_size)
    if extra:
        manifest["extra"] = extra

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ATDS v1] Wrote '{name}' ({modality}/{task}) -> {out} ({list(split_files.keys())})")
    return out


def split_train_val_test(tensors: Dict[str, np.ndarray], val_frac=0.1, test_frac=0.1, seed=42):
    n = next(iter(tensors.values())).shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = max(1, int(n * test_frac)) if n >= 5 else 0
    n_val = max(1, int(n * val_frac)) if n >= 10 else 0
    n_train = max(1, n - n_val - n_test)
    out = {"train": {k: v[idx[:n_train]] for k, v in tensors.items()}}
    if n_val > 0:
        out["val"] = {k: v[idx[n_train : n_train + n_val]] for k, v in tensors.items()}
    if n_test > 0:
        out["test"] = {k: v[idx[n_train + n_val :]] for k, v in tensors.items()}
    return out


def prepare_text(args: argparse.Namespace) -> None:
    if args.input:
        raw = Path(args.input).read_bytes()
    else:
        raw = (
            b"attention-rs trains transformers in pure Rust on Colab or local GPUs. " * 200
        )
    ids = np.frombuffer(raw, dtype=np.uint8).astype(np.uint32)
    seq = args.seq_len
    n_chunks = max(1, (len(ids) - 1) // seq)
    x = np.stack([ids[i * seq : i * seq + seq] for i in range(n_chunks)])
    y = np.stack([ids[i * seq + 1 : i * seq + 1 + seq] for i in range(n_chunks)])
    splits = split_train_val_test({"input_ids": x, "targets": y})
    write_atds(args.out, args.name or "text-lm", "text", "causal_lm", splits, vocab_size=256)


def prepare_image(args: argparse.Namespace) -> None:
    if args.input and not args.synthetic:
        from PIL import Image

        root = Path(args.input)
        classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
        xs, ys = [], []
        for cid, cname in enumerate(classes):
            for fp in (root / cname).iterdir():
                if fp.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                    continue
                im = Image.open(fp).convert("RGB").resize((args.size, args.size))
                arr = np.asarray(im, dtype=np.float32) / 255.0
                xs.append(np.transpose(arr, (2, 0, 1)))
                ys.append(cid)
        pixels = np.stack(xs).astype(np.float32)
        labels = np.asarray(ys, dtype=np.uint32)
        extra = {"class_names": classes}
    else:
        n, c, sz, k = args.samples, 3, args.size, args.num_classes
        rng = np.random.default_rng(42)
        labels = (np.arange(n) % k).astype(np.uint32)
        pixels = rng.normal(0, 0.25, size=(n, c, sz, sz)).astype(np.float32)
        for i in range(n):
            pixels[i] += (labels[i] - k / 2.0) * 0.6
        extra = {"class_names": [f"class_{i}" for i in range(k)]}

    splits = split_train_val_test({"pixels": pixels, "labels": labels})
    write_atds(
        args.out,
        args.name or "image-cls",
        "image",
        "classification",
        splits,
        num_classes=len(extra["class_names"]),
        extra=extra,
    )


def prepare_audio(args: argparse.Namespace) -> None:
    if args.input and not args.synthetic:
        import wave

        root = Path(args.input)
        classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
        xs, ys = [], []
        for cid, cname in enumerate(classes):
            for fp in (root / cname).glob("*.wav"):
                with wave.open(str(fp), "rb") as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                # Lightweight STFT log-magnitude spectrogram (zero torchaudio/librosa required)
                hop = max(1, len(pcm) // args.frames)
                win = args.n_mels * 2
                spec = np.zeros((args.n_mels, args.frames), dtype=np.float32)
                for f in range(args.frames):
                    seg = pcm[f * hop : f * hop + win]
                    if len(seg) < win:
                        seg = np.pad(seg, (0, win - len(seg)))
                    mag = np.abs(np.fft.rfft(seg * np.hanning(win)))[: args.n_mels]
                    spec[:, f] = np.log1p(mag)
                xs.append(spec)
                ys.append(cid)
        specs = np.stack(xs).astype(np.float32)
        labels = np.asarray(ys, dtype=np.uint32)
        extra = {"class_names": classes}
    else:
        n, m, f, k = args.samples, args.n_mels, args.frames, args.num_classes
        rng = np.random.default_rng(42)
        labels = (np.arange(n) % k).astype(np.uint32)
        specs = rng.normal(-0.2, 0.15, size=(n, m, f)).astype(np.float32)
        for i in range(n):
            band = int(labels[i] * m // k)
            specs[i, max(0, band - 2) : min(m, band + 3), :] += 1.4
        extra = {"class_names": [f"sound_{i}" for i in range(k)]}

    splits = split_train_val_test({"spectrograms": specs, "labels": labels})
    write_atds(
        args.out,
        args.name or "audio-cls",
        "audio",
        "classification",
        splits,
        num_classes=len(extra["class_names"]),
        extra=extra,
    )


def prepare_video(args: argparse.Namespace) -> None:
    n, t, c, sz, k = args.samples, args.frames, 3, args.size, args.num_classes
    rng = np.random.default_rng(42)
    labels = (np.arange(n) % k).astype(np.uint32)
    frames = rng.normal(0, 0.2, size=(n, t, c, sz, sz)).astype(np.float32)
    for i in range(n):
        sign = 1.0 if labels[i] % 2 == 0 else -1.0
        for fi in range(t):
            frames[i, fi] += sign * ((fi + 1) / t) + labels[i] * 0.3
    splits = split_train_val_test({"frames": frames, "labels": labels})
    write_atds(args.out, args.name or "video-cls", "video", "classification", splits, num_classes=k)


def prepare_multimodal(args: argparse.Namespace) -> None:
    if args.input and not args.synthetic:
        npz = np.load(args.input)
        data = {
            "stream_a": npz["stream_a"].astype(np.float32),
            "stream_b": npz["stream_b"].astype(np.float32),
            "labels": npz["labels"].astype(np.uint32),
        }
        k = int(data["labels"].max()) + 1
    else:
        n, k = args.samples, args.num_classes
        rng = np.random.default_rng(42)
        labels = (np.arange(n) % k).astype(np.uint32)
        a = rng.normal(0, 0.2, size=(n, 8, args.dim_a)).astype(np.float32)
        b = rng.normal(0, 0.2, size=(n, 12, args.dim_b)).astype(np.float32)
        for i in range(n):
            bias = float(labels[i]) - k / 2.0
            a[i] += bias * 0.7
            b[i] -= bias * 0.5
        data = {"stream_a": a, "stream_b": b, "labels": labels}

    splits = split_train_val_test(data)
    write_atds(args.out, args.name or "multimodal-cls", "multimodal", "classification", splits, num_classes=k)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare standardized ATDS v1 datasets for attention-rs.")
    sub = p.add_subparsers(dest="modality", required=True)

    pt = sub.add_parser("text")
    pt.add_argument("--input", help="Path to UTF-8 text corpus (optional; uses demo text if omitted)")
    pt.add_argument("--seq-len", type=int, default=64)
    pt.add_argument("--name", default=None)
    pt.add_argument("--out", required=True)

    pi = sub.add_parser("image")
    pi.add_argument("--input", help="Directory with one subfolder per class")
    pi.add_argument("--size", type=int, default=32)
    pi.add_argument("--samples", type=int, default=128)
    pi.add_argument("--num-classes", type=int, default=4)
    pi.add_argument("--synthetic", action="store_true")
    pi.add_argument("--name", default=None)
    pi.add_argument("--out", required=True)

    pa = sub.add_parser("audio")
    pa.add_argument("--input", help="Directory with one subfolder per class containing .wav files")
    pa.add_argument("--n-mels", type=int, default=32)
    pa.add_argument("--frames", type=int, default=32)
    pa.add_argument("--samples", type=int, default=128)
    pa.add_argument("--num-classes", type=int, default=4)
    pa.add_argument("--synthetic", action="store_true")
    pa.add_argument("--name", default=None)
    pa.add_argument("--out", required=True)

    pv = sub.add_parser("video")
    pv.add_argument("--frames", type=int, default=4)
    pv.add_argument("--size", type=int, default=16)
    pv.add_argument("--samples", type=int, default=96)
    pv.add_argument("--num-classes", type=int, default=4)
    pv.add_argument("--synthetic", action="store_true")
    pv.add_argument("--name", default=None)
    pv.add_argument("--out", required=True)

    pm = sub.add_parser("multimodal")
    pm.add_argument("--input", help="Path to .npz with stream_a, stream_b, labels")
    pm.add_argument("--dim-a", type=int, default=48)
    pm.add_argument("--dim-b", type=int, default=64)
    pm.add_argument("--samples", type=int, default=128)
    pm.add_argument("--num-classes", type=int, default=4)
    pm.add_argument("--synthetic", action="store_true")
    pm.add_argument("--name", default=None)
    pm.add_argument("--out", required=True)

    args = p.parse_args()
    {
        "text": prepare_text,
        "image": prepare_image,
        "audio": prepare_audio,
        "video": prepare_video,
        "multimodal": prepare_multimodal,
    }[args.modality](args)


if __name__ == "__main__":
    main()
