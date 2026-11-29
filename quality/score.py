"""Scores the end-to-end renders: every engine against the float32 model's picture of the same seed, int8 against
the bf16 release, fine-detail statistics, and lettering read by Apple Vision OCR.

    python quality/score.py [--csv results/quality-e2e.csv] [--json results/quality-e2e.json]

The headline question is not "is int8 close to bf16" (no two precisions of this model are: it amplifies last-bit
differences into a different rendering of the same scene) but "is int8 as close to the float32 model as the bf16
release is". So the table pairs d(int8, fp32) with d(bf16, fp32) case by case.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics

from common import CACHE, ROOT, detail, ocr, prompt, psnr, rel, ssim, text_scores, wanted, worst_tile_psnr

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

E2E = CACHE / "e2e"


def sign_test(wins, losses):
    """Two-sided exact binomial p for wins vs losses (ties dropped)."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results/quality-e2e.csv"))
    ap.add_argument("--json", default=str(ROOT / "results/quality-e2e.json"))
    a = ap.parse_args()
    cases = sorted(d for d in E2E.iterdir() if d.is_dir() and all((d / f"{e}.png").exists() for e in ("bf16", "int8", "fp32")))
    lettering = [d for d in cases if wanted(prompt(d.name.rsplit("-", 1)[0]))]
    texts = ocr([d / f"{e}.png" for d in lettering for e in ("bf16", "int8", "fp32")])
    rows = []
    for d in cases:
        p = d.name.rsplit("-", 1)[0]
        im = {e: np.asarray(Image.open(d / f"{e}.png").convert("RGB")) for e in ("bf16", "int8", "fp32")}
        lat = {e: np.load(d / f"{e}.npy") for e in ("bf16", "int8", "fp32")}
        r = dict(case=d.name)
        for e in ("bf16", "int8"):
            r[f"{e}_psnr_fp32"] = psnr(im[e], im["fp32"])
            r[f"{e}_ssim_fp32"] = ssim(im[e], im["fp32"])
            r[f"{e}_tile_fp32"] = worst_tile_psnr(im[e], im["fp32"])
            r[f"{e}_latent_rel_fp32"] = rel(lat[e], lat["fp32"])
        r["int8_psnr_bf16"] = psnr(im["int8"], im["bf16"])
        r["int8_ssim_bf16"] = ssim(im["int8"], im["bf16"])
        r["int8_latent_rel_bf16"] = rel(lat["int8"], lat["bf16"])
        for e in ("bf16", "int8", "fp32"):
            r[f"{e}_hf"], r[f"{e}_lap"] = detail(im[e])
            r[f"{e}_mean"] = float(im[e].mean())
        if d in lettering:
            for e in ("bf16", "int8", "fp32"):
                r[f"{e}_ocr_chars"], r[f"{e}_ocr_words"], r[f"{e}_ocr_phrases"] = text_scores(prompt(p), texts[d / f"{e}.png"])
        rows.append(r)
        print(f"{d.name:22s} to fp32: bf16 {r['bf16_psnr_fp32']:.2f} dB / int8 {r['int8_psnr_fp32']:.2f} dB   "
              f"int8 to bf16 {r['int8_psnr_bf16']:.2f} dB", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})

    def col(k, rs=rows):
        return [r[k] for r in rs if k in r]

    def stats(k, rs=rows):
        v = col(k, rs)
        return dict(mean=statistics.fmean(v), median=statistics.median(v), min=min(v), max=max(v), n=len(v))

    closer = sum(r["int8_psnr_fp32"] > r["bf16_psnr_fp32"] for r in rows)
    farther = sum(r["int8_psnr_fp32"] < r["bf16_psnr_fp32"] for r in rows)
    gap = [r["int8_psnr_fp32"] - r["bf16_psnr_fp32"] for r in rows]
    s = dict(
        cases=len(rows), lettering_cases=len(lettering),
        psnr_to_fp32={e: stats(f"{e}_psnr_fp32") for e in ("bf16", "int8")},
        ssim_to_fp32={e: stats(f"{e}_ssim_fp32") for e in ("bf16", "int8")},
        worst_tile_psnr_to_fp32={e: stats(f"{e}_tile_fp32") for e in ("bf16", "int8")},
        latent_rel_to_fp32={e: stats(f"{e}_latent_rel_fp32") for e in ("bf16", "int8")},
        int8_to_bf16=dict(psnr=stats("int8_psnr_bf16"), ssim=stats("int8_ssim_bf16"), latent_rel=stats("int8_latent_rel_bf16")),
        int8_minus_bf16_psnr_to_fp32=dict(mean=statistics.fmean(gap), median=statistics.median(gap), min=min(gap), max=max(gap),
                                          stdev=statistics.stdev(gap)),
        int8_closer_to_fp32=dict(closer=closer, farther=farther, sign_test_p=sign_test(closer, farther)),
        worst_cases_for_int8=sorted(({"case": r["case"], "gap_db": round(r["int8_psnr_fp32"] - r["bf16_psnr_fp32"], 2)} for r in rows),
                                    key=lambda x: x["gap_db"])[:5],
        detail_ratio_to_bf16={e: dict(hf=stats(f"{e}_hf_ratio", [dict(**r, **{f"{e}_hf_ratio": r[f"{e}_hf"] / r["bf16_hf"]}) for r in rows]),
                                      lap=stats(f"{e}_lap_ratio", [dict(**r, **{f"{e}_lap_ratio": r[f"{e}_lap"] / r["bf16_lap"]}) for r in rows]))
                              for e in ("int8", "fp32")},
        mean_brightness_diff_int8_bf16=stats("d", [dict(d=r["int8_mean"] - r["bf16_mean"]) for r in rows]),
    )
    if lettering:
        lr = [r for r in rows if "bf16_ocr_chars" in r]
        s["ocr"] = {e: {m: statistics.fmean(col(f"{e}_ocr_{m}", lr)) for m in ("chars", "words", "phrases")} for e in ("bf16", "int8", "fp32")}
        s["ocr_phrases_int8_vs_bf16"] = dict(higher=sum(r["int8_ocr_phrases"] > r["bf16_ocr_phrases"] for r in lr),
                                             lower=sum(r["int8_ocr_phrases"] < r["bf16_ocr_phrases"] for r in lr),
                                             equal=sum(r["int8_ocr_phrases"] == r["bf16_ocr_phrases"] for r in lr))
    with open(a.json, "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
