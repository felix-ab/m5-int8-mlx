"""End-to-end renders of the fixed prompt set with three transformers from the same prompt encoding and the same
noise: the bf16 port as released, this repository's int8 engine, and the float32 model (strict, TF32 off).

    python quality/e2e.py [--engines bf16,int8,fp32] [--seeds 101,202] [--size 2048x2048]

Writes .cache/quality/e2e/<prompt>-<seed>/<engine>.png and <engine>.npy (final latents). Resumable: cases
already rendered are skipped. Every latent is decoded by the port's float32 VAE (TF32 off), so the pictures
differ only through the transformer. Seeds 101 and 202 were fixed before any picture was rendered.
"""
from __future__ import annotations

import argparse
import json
import time

from common import CACHE, BF16, F32, encoding, engines, prompt, weights, PROMPTS  # noqa: F401 (sets TF32 off)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from minimax_h3_mlx import layout as L  # noqa: E402
from minimax_h3_mlx.dit import rope_tables  # noqa: E402
from minimax_h3_mlx.torch_randn import randn  # noqa: E402
from minimax_h3_mlx.vae import VAE, to_uint8  # noqa: E402

OUT = CACHE / "e2e"


def denoise(dit, text_h, lay, seed, rope):
    noise = randn((1, L.CHANNELS, 1, lay.latent_h, lay.latent_w), seed)
    rows = mx.array(L.patchify(np.asarray(noise, np.float32).reshape(L.CHANNELS, lay.latent_h, lay.latent_w)))
    t, sigmas = L.sampling_grid()
    ref_t = dit.t_index(L.REFERENCE_T)
    target = slice(lay.target_start, lay.length)
    for i in range(len(t)):
        v = dit(rows, text_h, lay.runs(dit.t_index(float(t[i])), ref_t), rope, step=i, target=target)
        rows = rows + mx.array(np.float32(sigmas[i]) - np.float32(sigmas[i + 1])) * v
        mx.eval(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="bf16,int8,fp32")
    ap.add_argument("--seeds", default="101,202")
    ap.add_argument("--size", default="2048x2048")
    ap.add_argument("--prompts", default=",".join(sorted(p.stem for p in PROMPTS.glob("*.txt"))))
    a = ap.parse_args()
    names = a.engines.split(",")
    width, height = (int(v) for v in a.size.split("x"))
    canvas = L.canvas_size(height, width)
    root = weights()
    vae = VAE.load(root / "vae/diffusion_pytorch_model.safetensors", json.loads((root / "vae/config.json").read_text()))
    dits = engines(names)
    log = OUT / "renders.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:  # one engine at a time over all cases: the fast ones finish first
        dit = dits[name]
        for p in a.prompts.split(","):
            for seed in (int(s) for s in a.seeds.split(",")):
                case = OUT / f"{p}-{seed}"
                if (case / f"{name}.png").exists():
                    continue
                case.mkdir(exist_ok=True)
                enc = encoding(prompt(p))
                lay = L.Layout(n_text=enc.shape[0], text_tags=np.full(enc.shape[0], L.TEXT_TAG),
                               latent_h=canvas[0] // L.RATIO, latent_w=canvas[1] // L.RATIO)
                t0 = time.perf_counter()
                text_h = dit.embed_text(enc)
                rope = rope_tables(lay.position_ids(), F32 if name == "fp32" else BF16)
                rows = denoise(dit, text_h, lay, seed, rope)
                t1 = time.perf_counter()
                np.save(case / f"{name}.npy", np.array(rows))
                pixels = to_uint8(vae.decode(L.unpatchify(rows, lay.latent_h, lay.latent_w)))
                Image.fromarray(pixels).save(case / f"{name}.png", compress_level=3)
                mx.clear_cache()
                with open(log, "a") as f:
                    f.write(json.dumps(dict(case=case.name, engine=name, denoise_s=round(t1 - t0, 2),
                                            tokens=lay.length, date=time.strftime("%H:%M:%S"))) + "\n")
                print(f"{case.name} {name}: denoise {t1 - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
