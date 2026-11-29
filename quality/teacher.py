"""Per-block and per-pass error of the bf16 and int8 transformers against strict float32, teacher-forced: every
engine is fed the float32 model's own inputs, so the numbers are one step of error, free of the chaos that
amplifies it over a whole trajectory.

    python quality/teacher.py <prompt name> <seed> [--size 2048x2048] [--out results/teacher-<prompt>-<seed>.json]

Along the float32 trajectory, at each of the six steps:
  * per block: the block's input h (float32) goes through the float32 block, the bf16 block (h rounded to bf16, as
    the release holds its stream) and the int8 block (float32 stream). Error = ||update - update_fp32|| /
    ||update_fp32||, update = block output - h: what the block adds to the stream.
  * per pass: the step's input latents go through all 50 blocks of each engine (each on its own stream), and the
    velocity is compared with the float32 velocity.
About 6 minutes per case on an M5 Max.
"""
from __future__ import annotations

import argparse
import json
import time

from common import BF16, F32, ROOT, encoding, engines, int8_tables, prompt, rel  # (importing common sets TF32 off)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from minimax_h3_mlx import layout as L  # noqa: E402
from minimax_h3_mlx.dit import EPS, _cast, rope_tables, transformer_block  # noqa: E402
from minimax_h3_mlx.ops import rms_norm_torch  # noqa: E402
from minimax_h3_mlx.torch_randn import randn  # noqa: E402


def urel(y, h, ref):
    """Relative error of a block's update to the stream."""
    d = ref - h
    return float(mx.linalg.norm((y.astype(F32) - h) - d) / mx.linalg.norm(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("seed", type=int)
    ap.add_argument("--size", default="2048x2048")
    ap.add_argument("--out")
    a = ap.parse_args()
    width, height = (int(v) for v in a.size.split("x"))
    canvas = L.canvas_size(height, width)
    enc = encoding(prompt(a.prompt))
    e = engines(["bf16", "fp32", "int8"])
    d16, d32, d8 = e["bf16"], e["fp32"], e["int8"]
    tables = int8_tables()
    lay = L.Layout(n_text=enc.shape[0], text_tags=np.full(enc.shape[0], L.TEXT_TAG),
                   latent_h=canvas[0] // L.RATIO, latent_w=canvas[1] // L.RATIO)
    noise = randn((1, L.CHANNELS, 1, lay.latent_h, lay.latent_w), a.seed)
    rows = mx.array(L.patchify(np.asarray(noise, np.float32).reshape(L.CHANNELS, lay.latent_h, lay.latent_w)))
    t16, t32 = d16.embed_text(enc), d32.embed_text(enc)
    rope16, rope32 = rope_tables(lay.position_ids(), BF16), rope_tables(lay.position_ids(), F32)
    mx.eval(t16, t32, *rope16, *rope32)
    t, sigmas = L.sampling_grid()
    ref_t = d16.t_index(L.REFERENCE_T)
    target = slice(lay.target_start, lay.length)
    m = lay.length
    report = dict(prompt=a.prompt, seed=a.seed, canvas=canvas, tokens=m, steps=[])
    t_start = time.time()
    for i in range(len(t)):
        runs = lay.runs(d16.t_index(float(t[i])), ref_t)
        combos = sorted({(tt, tag) for _, _, tt, tag in runs})
        key = {c: j for j, c in enumerate(combos)}
        block_runs = [(s, e_, key[(tt, tag)]) for s, e_, tt, tag in runs]
        combo = np.zeros(m, np.int32)
        for s, e_, tt, tag in runs:
            combo[s:e_] = key[(tt, tag)]
        combo = mx.array(combo)
        d8.kernels = d8._for(m)
        # the float32 pass, block by block, with the bf16 and int8 blocks evaluated on the same input
        h = mx.concatenate([t32, mx.addmm(d32.proj_in[1], rows, d32.proj_in[0].T)], axis=0)
        per_block = []
        for b in range(50):
            w16 = d16._load_block(b)
            w32 = _cast(w16, F32)
            tb = mx.load(str(tables / f"{b:02d}.safetensors"))
            mods16 = [d16.tables[b][tt, tag] for tt, tag in combos]
            mods32 = [d32.tables[b][tt, tag] for tt, tag in combos]
            y32 = transformer_block(h, w32, block_runs, mods32, *rope32)
            y16 = transformer_block(h.astype(BF16), w16, block_runs, mods16, *rope16)
            y8 = d8.block(b, tb, h, combos, combo, *rope16)
            mx.eval(y32, y16, y8)
            per_block.append(dict(block=b, bf16=urel(y16, h, y32), int8=urel(y8, h, y32),
                                  int8_vs_bf16=float(mx.linalg.norm(y8 - y16.astype(F32)) / mx.linalg.norm(y16.astype(F32) - h))))
            h = y32
            del w16, w32, tb
        ht = rms_norm_torch(h[target], d32.norm_out_weight, EPS)
        ht = ht * (1.0 + d32.norm_out_table[runs[-1][2], 1]) + d32.norm_out_table[runs[-1][2], 0]
        v32 = mx.addmm(d32.heads[i][1], ht, d32.heads[i][0].T)
        v16 = d16(rows, t16, runs, rope16, step=i, target=target)
        v8 = d8(rows, t16, runs, rope16, step=i, target=target)
        mx.eval(v32, v16, v8)
        if i == 0:  # this loop must be the port's float32 pass
            check = d32(rows, t32, runs, rope32, step=0, target=target)
            report["loop_vs_port_fp32"] = rel(check, v32)
        step = dict(step=i + 1, pass_bf16=rel(v16, v32), pass_int8=rel(v8, v32), pass_int8_vs_bf16=rel(v8, v16),
                    block_bf16_median=float(np.median([r["bf16"] for r in per_block])),
                    block_int8_median=float(np.median([r["int8"] for r in per_block])), blocks=per_block)
        report["steps"].append(step)
        print(f"step {i + 1}: pass bf16 {step['pass_bf16'] * 100:.2f} %  int8 {step['pass_int8'] * 100:.2f} %   "
              f"median block bf16 {step['block_bf16_median'] * 100:.2f} %  int8 {step['block_int8_median'] * 100:.2f} %  "
              f"({time.time() - t_start:.0f} s)", flush=True)
        rows = rows + mx.array(np.float32(sigmas[i]) - np.float32(sigmas[i + 1])) * v32
        mx.eval(rows)
    out = a.out or ROOT / f"results/teacher-{a.prompt}-{a.seed}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {out}; loop vs port float32 pass: {report['loop_vs_port_fp32']:.2e}")


if __name__ == "__main__":
    main()
