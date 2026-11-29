"""One MiniMax-H3-Image transformer block at its real shapes, synthetic weights: the bf16 block as the open MLX port
computes it, the same block under `mx.compile`, and the int8 block (four int8 products, five fused kernels, float32
residual stream). Needs only `mlx` and `numpy`.

    python bench/block.py [--tokens 4326] [--rounds 5]

Interleaved rounds as in gemm.py; each sample is the mean of `--reps` blocks run back to back.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from common import ROOT, summary, sysinfo, temperature
from m5int8 import kernels as K
from m5int8.h3 import FastDiT, block_tables
from reference_block import transformer_block

BF16, F32 = mx.bfloat16, mx.float32
TEXT = 230


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4326)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    n, n_txt = a.tokens, TEXT
    info = sysinfo()
    mx.random.seed(0)
    pre = "transformer_blocks.0."
    shapes = {"attn.to_q": (7168, 5376), "attn.to_k": (7168, 5376), "attn.to_v": (7168, 5376),
              "attn.to_out.0": (5376, 7168), "ff.net.0.proj": (28672, 5376), "ff.net.2": (5376, 14336)}
    params = {pre + k + ".weight": (mx.random.normal(s) * 0.02).astype(BF16) for k, s in shapes.items()}
    for k in ("norm1", "norm2"):
        params[pre + k + ".weight"] = mx.ones((5376,), dtype=BF16)
    for k in ("attn.norm_q", "attn.norm_k"):
        params[pre + k + ".weight"] = mx.ones((128,), dtype=BF16)
    mx.eval(params)
    w = {k: params[pre + k + ".weight"] for k in shapes}
    for k in ("norm1.weight", "norm2.weight", "attn.norm_q.weight", "attn.norm_k.weight"):
        w[k] = params[pre + k]
    tables = block_tables(params, 0)
    h = mx.random.normal((n, 5376))
    ang = mx.random.uniform(-3, 3, (n, 96))
    cos, sin = mx.cos(ang), mx.sin(ang)
    table = (mx.random.normal((1, 2, 6, 5376)) * 0.1).astype(BF16)
    runs = [(0, n_txt, 0), (n_txt, n, 1)]
    combos = [(0, 1), (0, 0)]
    mods = [table[t, tag] for t, tag in combos]
    hb, cb, sb = h.astype(BF16), cos.astype(BF16), sin.astype(BF16)
    mx.eval(h, cos, sin, hb, cb, sb, mods)

    class One(FastDiT):  # the engine's block, without a model around it
        def __init__(self, tile):
            self.resident, self.kernels, self._mods = False, K.Kernels(tile), {}
            self.dit = type("D", (), {"tables": [table]})()
            self.errors = self.selftest()

    tile = (64, 64, 2) if n <= 8192 else (256, 64, 8)  # the engine's choice (FastDiT.TILES)
    one = One(tile)
    combo = mx.array(np.array([0] * n_txt + [1] * (n - n_txt), np.int32))
    compiled = mx.compile(lambda h, w, mods, cos, sin: transformer_block(h, w, runs, mods, cos, sin))
    fs = {"bf16 (port)": lambda: transformer_block(hb, w, runs, mods, cb, sb),
          "bf16 + mx.compile": lambda: compiled(hb, w, mods, cb, sb),
          "int8": lambda: one.block(0, tables, h, combos, combo, cos, sin)}
    plain, fused = fs["bf16 (port)"](), fs["bf16 + mx.compile"]()
    mx.eval(plain, fused)
    identical = bool(mx.array_equal(plain.view(mx.uint16), fused.view(mx.uint16)).item())
    out8 = fs["int8"]().astype(F32)
    b = plain.astype(F32)
    upd = lambda y: y - h  # noqa: E731  the block's update to the stream, which is what the products produce
    err = float(mx.linalg.norm(upd(out8) - upd(b)) / mx.linalg.norm(upd(b)))
    for f in fs.values():
        mx.eval(f())
    times = {k: [] for k in fs}
    order = list(fs)
    t0, c0 = time.time(), temperature()
    for r in range(a.rounds):
        random.Random(r).shuffle(order)
        for k in order:
            s = time.perf_counter()
            while time.perf_counter() - s < 0.3:
                mx.eval(fs[k]())
            mx.synchronize()
            s = time.perf_counter()
            for _ in range(a.reps):
                mx.eval(fs[k]())
            mx.synchronize()
            times[k].append((time.perf_counter() - s) / a.reps * 1e3)
    rows = {k: {x: round(v, 2) for x, v in summary(ts).items()} for k, ts in times.items()}
    base = rows["bf16 (port)"]["median"]
    for k, r in rows.items():
        print(f"{k:20s} {r['median']:7.1f} ms  (range {r['min']:.1f}-{r['max']:.1f}, {a.rounds} rounds)  "
              f"{base / r['median']:.2f}x")
    print(f"mx.compile bit-identical: {identical}; int8 block update vs bf16 block update: {err * 100:.2f} % "
          f"(synthetic weights; real-activation errors are in quality/)")
    result = dict(sysinfo=info, tokens=n, tile=tile, rounds=a.rounds, reps=a.reps, ms=rows, raw_ms=times,
                  compile_bit_identical=identical, int8_vs_bf16_update_rel=err, kernel_selftest=one.errors,
                  seconds=round(time.time() - t0, 1), celsius_start=c0, celsius_end=temperature())
    out = a.out or ROOT / "results" / f"block-{n}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
