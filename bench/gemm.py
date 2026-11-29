"""GEMM throughput at MiniMax-H3-Image's linear-layer shapes on Apple silicon: MLX's own float16 / bfloat16 /
8-bit-quantized GEMMs against Metal 4 `matmul2d` on float16, bfloat16 and int8 x int8 -> int32 operands.

    python bench/gemm.py                         # both canvas sizes, about two minutes on an M5 Max
    python bench/gemm.py --tokens 4326 --rounds 3
    python bench/gemm.py --out results/run.json

Needs only `mlx` and `numpy`. Weights are random: GEMM time depends on shapes, not values.

Rows M are tokens: 4,326 = a 2048 x 2048 canvas (4,096 image + 230 text tokens), 16,614 = 4096 x 4096 (16,384 +
230). K x N are the four products of each of the model's 50 blocks (hidden 5,376, 56 heads x 128, SwiGLU 14,336).

Timing: every path runs `--reps` calls back to back after a ramp (an idle Apple GPU clocks down, so the first
burst after a pause is slow), and the paths are interleaved in a fresh random order in each of `--rounds` rounds,
so drift (heat, clocks) hits all of them alike. Reported: TFLOPS = 2 M K N / time, median and range over rounds.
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

SHAPES = {"qkv": (5376, 21504), "out": (7168, 5376), "ff0": (5376, 28672), "ff2": (14336, 5376)}  # K, N


def check():
    """Correctness before timing: int8 path exact against numpy's int64 product; float paths close to float64."""
    rng = np.random.default_rng(0)
    m, k, n = 200, 512, 256
    a = rng.integers(-127, 128, (m, k)).astype(np.int8)
    b = rng.integers(-127, 128, (n, k)).astype(np.int8)
    want = a.astype(np.int64) @ b.astype(np.int64).T  # |sum| <= 512 * 127^2 < 2^24: exact in float32
    kern = K.Kernels((64, 64, 2))
    mp = kern.padded(m)
    xq = mx.array(np.vstack([a, np.zeros((mp - m, k), np.int8)]))
    # unit scales, float32 output through the residual epilogue (h = 0, gate = 1): out = float(int32 sum)
    got = kern.gemm_add(xq, mx.ones((m,)), mx.array(b), mx.ones((1, n)), mx.zeros((m,), dtype=mx.int32),
                        mx.zeros((m, n)))
    exact = bool(np.array_equal(np.array(got).astype(np.int64), want))
    x = rng.standard_normal((m, k)).astype(np.float32)
    w = rng.standard_normal((n, k)).astype(np.float32)
    ref = x.astype(np.float64) @ w.astype(np.float64).T
    errs = {}
    for name, dt in (("fp16", K.F16), ("bf16", K.BF16)):
        g = K.FloatGemm(dt)
        xp = mx.array(np.vstack([x, np.zeros((g.padded(m) - m, k), np.float32)])).astype(dt)
        errs["mpp_" + name] = float(np.linalg.norm(np.array(g(xp, mx.array(w).astype(dt), m).astype(mx.float32)) - ref)
                                    / np.linalg.norm(ref))
        errs["mlx_" + name] = float(np.linalg.norm(np.array((mx.array(x).astype(dt) @ mx.array(w).astype(dt).T)
                                                            .astype(mx.float32)) - ref) / np.linalg.norm(ref))
    return dict(int8_exact=exact, float_rel_err_vs_f64=errs)


def paths(m, k, n, tile):
    """{name: zero-argument callable returning the output array} for one shape."""
    mx.random.seed(1)
    x = mx.random.normal((m, k))
    w = mx.random.normal((n, k)) * 0.02
    out = {}
    xb, wb, xh, wh = x.astype(K.BF16), w.astype(K.BF16), x.astype(K.F16), w.astype(K.F16)
    wq, sc, bi = mx.quantize(wb, group_size=64, bits=8)
    mx.eval(xb, wb, xh, wh, wq, sc, bi)
    out["mlx_bf16"] = lambda: xb @ wb.T
    out["mlx_fp16"] = lambda: xh @ wh.T
    out["mlx_q8_bf16"] = lambda: mx.quantized_matmul(xb, wq, sc, bi, transpose=True, group_size=64, bits=8)
    for t in tile:
        tag = f"{t[0]}x{t[1]}"
        for name, dt in (("fp16", K.F16), ("bf16", K.BF16)):
            g = K.FloatGemm(dt, t)
            xp = mx.concatenate([x, mx.zeros((g.padded(m) - m, k))]).astype(dt)
            wp = w.astype(dt)
            mx.eval(xp, wp)
            out[f"mpp_{name}_{tag}"] = (lambda g=g, xp=xp, wp=wp: g(xp, wp, m))
        kern = K.Kernels(t)
        mp = kern.padded(m)
        xq = mx.concatenate([mx.random.randint(-127, 128, (m, k)), mx.zeros((mp - m, k), dtype=mx.int32)]).astype(mx.int8)
        wq8 = mx.random.randint(-127, 128, (n, k)).astype(mx.int8)
        sx, rn = mx.full((m,), 1e-4), mx.full((n,), 1e-3)
        mx.eval(xq, wq8, sx, rn)
        # the engine's kernel as used: int32 sums scaled per row and column, written as float16
        out[f"mpp_int8_{tag}"] = (lambda kern=kern, xq=xq, wq8=wq8, sx=sx, rn=rn: kern.gemm(xq, sx, (wq8, rn)))
    return out


def time_one(f, reps, ramp_s=0.3):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < ramp_s:  # ramp the clocks, untimed
        mx.eval(f())
    mx.synchronize()
    t = time.perf_counter()
    mx.eval([f() for _ in range(reps)])
    mx.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="4326,16614")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--shapes", default=",".join(SHAPES), help="products to time, in this order")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    info = sysinfo()
    print(json.dumps(info))
    ok = check()
    print("correctness:", json.dumps(ok))
    if not ok["int8_exact"]:
        raise SystemExit("int8 kernel is not exact on this machine; not timing it")
    rows, raw = [], {}
    t_start, temp_start = time.time(), temperature()
    for m in (int(v) for v in a.tokens.split(",")):
        tiles = [(64, 64, 2), (256, 64, 8)]
        for name in a.shapes.split(","):
            k, n = SHAPES[name]
            fs = paths(m, k, n, tiles)
            for f in fs.values():  # compile and warm
                mx.eval(f())
            times = {p: [] for p in fs}
            order = list(fs)
            for r in range(a.rounds):
                random.Random(r * 7919 + m + k).shuffle(order)
                for p in order:
                    times[p].append(time_one(fs[p], a.reps))
            flop = 2 * m * k * n
            for p, ts in times.items():
                s = summary([flop / t / 1e12 for t in ts])
                rows.append(dict(tokens=m, product=name, K=k, N=n, path=p, **{f"tflops_{x}": round(v, 2) for x, v in s.items() if x != "n"}, rounds=s["n"]))
                raw[f"{m}/{name}/{p}"] = ts
            line = "  ".join(f"{r['path']} {r['tflops_median']:.1f}" for r in sorted(rows[-len(times):], key=lambda r: -r["tflops_median"]))
            print(f"M={m} {name} K={k} N={n}: {line}", flush=True)
            del fs
            mx.clear_cache()
    result = dict(sysinfo=info, correctness=ok, rounds=a.rounds, reps=a.reps, seconds=round(time.time() - t_start, 1),
                  celsius_start=temp_start, celsius_end=temperature(), rows=rows, raw_seconds=raw)
    out = a.out or ROOT / "results" / f"gemm-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out} ({result['seconds']} s, SoC {temp_start} -> {result['celsius_end']} C)")


if __name__ == "__main__":
    main()
