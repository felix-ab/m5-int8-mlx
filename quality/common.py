"""Shared pieces of the quality checks: model location, engines, prompt encodings, image metrics.

Every quality script runs with MLX_ENABLE_TF32=0. On the M5, MLX computes float32 GEMMs in TF32 by default
(relative error about 8e-4 against float64 at K = 1024, against 4e-7 with it off), so a "float32" reference that
leaves it on is not one.
"""
from __future__ import annotations

import os

os.environ["MLX_ENABLE_TF32"] = "0"  # before mlx is imported

import hashlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import unicodedata  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
CACHE = Path(os.environ.get("M5INT8_CACHE", ROOT / ".cache/quality"))
PROMPTS = ROOT / "quality/prompts"
F32, BF16 = mx.float32, mx.bfloat16


def weights() -> Path:
    """The bf16 MLX weights (VisualInference/MiniMax-H3-Image-MLX-bf16), from $H3_WEIGHTS or the HF cache."""
    if "H3_WEIGHTS" in os.environ:
        return Path(os.environ["H3_WEIGHTS"])
    hubs = [Path(os.environ["HF_HUB_CACHE"])] if "HF_HUB_CACHE" in os.environ else []
    hubs += [Path.home() / ".cache/huggingface/hub", Path.home() / "Services/m5-image-inference/models/hf/hub"]
    for hub in hubs:
        snaps = sorted((hub / "models--VisualInference--MiniMax-H3-Image-MLX-bf16/snapshots").glob("*"))
        if snaps:
            return snaps[-1]
    raise SystemExit("MiniMax-H3-Image-MLX-bf16 not found: set H3_WEIGHTS to its directory")


def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text().strip()


def encoding(text: str):
    """The prompt through the port's bf16 text encoder (hidden_states[50]), cached on disk. All engines share it:
    only the transformer is under test."""
    saved = CACHE / "encodings" / (hashlib.sha256(text.encode()).hexdigest()[:24] + ".npy")
    if saved.exists():
        return mx.array(np.load(saved)).astype(BF16)
    from minimax_h3_mlx.pipeline import Pipeline

    _, h = Pipeline(weights()).encode_prompt(text)
    saved.parent.mkdir(parents=True, exist_ok=True)
    np.save(saved, np.array(h.astype(F32)))
    return h


def int8_tables() -> Path:
    """The int8 tables of all 50 blocks (18 GB, built once from the bf16 weights in about a minute)."""
    from m5int8.h3 import convert

    return convert(weights() / "dit", CACHE / "int8-tables", progress=lambda i: print(f"\rint8 tables {i}/50", end="", flush=True))


def engines(names):
    """{name: DiT-like callable}: 'bf16' the port as released, 'fp32' the same model in float32 (weights cast block
    by block), 'int8' this repository's engine over the bf16 port."""
    from minimax_h3_mlx.dit import DiT

    root = weights() / "dit"
    out = {}
    if "bf16" in names or "int8" in names:
        out["bf16"] = DiT(root, stream=True, dtype=BF16)
    if "fp32" in names:
        out["fp32"] = DiT(root, stream=True, dtype=F32)
    if "int8" in names:
        from m5int8.h3 import FastDiT

        out["int8"] = FastDiT(out["bf16"], int8_tables())
    return {k: v for k, v in out.items() if k in names}


# ------------------------------------------------------------------------------------------- metrics

def rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def psnr(a, b) -> float:
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def luma(a):
    a = np.asarray(a, np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _box(x, k):
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a, b, k=8) -> float:
    """Mean SSIM of the luma over k x k windows (uniform weights)."""
    x, y = luma(a), luma(b)
    mx_, my = _box(x, k), _box(y, k)
    vx, vy, cxy = _box(x * x, k) - mx_ ** 2, _box(y * y, k) - my ** 2, _box(x * y, k) - mx_ * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float((((2 * mx_ * my + c1) * (2 * cxy + c2)) / ((mx_ ** 2 + my ** 2 + c1) * (vx + vy + c2))).mean())


def worst_tile_psnr(a, b, tile=256) -> float:
    """PSNR of the worst 256 x 256 tile: a localized change shows here and not in the average."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    h, w = a.shape[0] // tile * tile, a.shape[1] // tile * tile
    d = ((a[:h, :w] - b[:h, :w]) ** 2).reshape(h // tile, tile, w // tile, tile, 3).mean(axis=(1, 3, 4))
    return float((10 * np.log10(255.0 ** 2 / np.maximum(d, 1e-9))).min())


def detail(a):
    """(share of luma spectrum energy above a quarter of Nyquist, variance of the luma Laplacian)."""
    x = luma(a)
    f = np.abs(np.fft.rfft2(x - x.mean())) ** 2
    r = np.sqrt(np.fft.fftfreq(x.shape[0])[:, None] ** 2 + np.fft.rfftfreq(x.shape[1])[None, :] ** 2) / 0.5
    lap = x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    return float(f[r > 0.25].sum() / f.sum()), float(lap.var())


# ------------------------------------------------------------------------------------------- lettering (Apple Vision OCR)

def wanted(text):
    return re.findall(r'"([^"]+)"', text)


def _norm(text):
    return "".join(c for c in text.lower() if not c.isspace() and not unicodedata.category(c).startswith("P"))


def _words(text):
    text = "".join(" " if unicodedata.category(c).startswith(("P", "Z", "S")) else c for c in text.lower())
    return [w for w in text.split() if len(w) >= 2 or w.isdigit()]


def text_scores(text, lines):
    """(character recall, word recall, share of quoted phrases read exactly) of OCR `lines` against the quoted
    phrases of the prompt, or None if it asks for no lettering."""
    phrases = wanted(text)
    if not phrases:
        return None
    target, read = " ".join(phrases), " ".join(lines)
    t, r = Counter(_norm(target)), Counter(_norm(read))
    chars = sum(min(n, r[c]) for c, n in t.items()) / sum(t.values())
    tw, rw = Counter(_words(target)), Counter(_words(read))
    words = sum(min(n, rw[w]) for w, n in tw.items()) / max(sum(tw.values()), 1)
    exact = sum(1 for p in phrases if _norm(p) in _norm(read)) / len(phrases)
    return chars, words, exact


def ocr(paths):
    """{path: [lines]} through tools/ocr.swift (Apple Vision, accurate, no language correction), cached."""
    out, todo = {}, []
    for p in paths:
        cache = p.with_suffix(".ocr.json")
        if cache.exists() and cache.stat().st_mtime >= p.stat().st_mtime:
            out[p] = json.loads(cache.read_text())
        else:
            todo.append(p)
    for i in range(0, len(todo), 8):
        chunk = todo[i:i + 8]
        result = subprocess.run(["swift", str(ROOT / "tools/ocr.swift"), *map(str, chunk)], capture_output=True, text=True)
        read = json.loads(result.stdout)
        for p in chunk:
            p.with_suffix(".ocr.json").write_text(json.dumps(read.get(str(p), []), ensure_ascii=False))
            out[p] = read.get(str(p), [])
    return out
