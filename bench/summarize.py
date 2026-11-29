"""Tables of record from a directory of gemm-*.json and block-*.json runs.

    python bench/summarize.py results/<tag>      -> prints Markdown, writes results/<tag>/summary.json

Per path: the median over every round of every run, and the spread of the per-run medians (run-to-run variance,
which on a passively heating laptop is the larger one). Ratios are computed within each run, then summarized.
"""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
gemm = [json.loads(p.read_text()) for p in sorted(d.glob("gemm-*.json"))]
block = [json.loads(p.read_text()) for p in sorted(d.glob("block-*.json"))]
out = {"sysinfo": (gemm or block)[0]["sysinfo"], "gemm": {}, "block": {}}
PATHS = ["mpp_int8_64x64", "mpp_int8_256x64", "mlx_bf16", "mlx_fp16", "mlx_q8_bf16", "mpp_bf16_64x64",
         "mpp_bf16_256x64", "mpp_fp16_64x64", "mpp_fp16_256x64"]
lines = []
for tokens in sorted({r["tokens"] for g in gemm for r in g["rows"]}):
    runs = [g for g in gemm if g["rows"][0]["tokens"] == tokens]
    products = list(dict.fromkeys(r["product"] for g in runs for r in g["rows"]))
    lines += [f"\n**GEMM TFLOPS, M = {tokens:,}** ({len(runs)} runs x {runs[0]['rounds']} rounds; median of all rounds, "
              f"range of per-run medians)\n", "| path | " + " | ".join(products) + " |", "|---|" + "---|" * len(products)]
    for path in PATHS:
        cells = []
        for prod in products:
            pooled, per_run = [], []
            for g in runs:
                r = next(r for r in g["rows"] if r["product"] == prod and r["path"] == path)
                k, n = r["K"], r["N"]
                ts = g["raw_seconds"][f"{tokens}/{prod}/{path}"]
                tf = [2 * tokens * k * n / t / 1e12 for t in ts]
                pooled += tf
                per_run.append(statistics.median(tf))
            out["gemm"].setdefault(str(tokens), {}).setdefault(prod, {})[path] = dict(
                median=statistics.median(pooled), run_min=min(per_run), run_max=max(per_run), samples=len(pooled))
            cells.append(f"{statistics.median(pooled):.1f} ({min(per_run):.0f}-{max(per_run):.0f})")
        lines.append(f"| {path} | " + " | ".join(cells) + " |")
    ratios = {}
    for prod in products:
        rs = []
        for g in runs:
            get = lambda p: next(r["tflops_median"] for r in g["rows"] if r["product"] == prod and r["path"] == p)  # noqa: E731
            rs.append(max(get("mpp_int8_64x64"), get("mpp_int8_256x64")) / max(get("mlx_bf16"), get("mlx_fp16")))
        ratios[prod] = dict(median=statistics.median(rs), min=min(rs), max=max(rs))
    out["gemm"][str(tokens)]["int8_over_best_mlx_float"] = ratios
    lines.append("| **int8 / best of MLX bf16, fp16 (per run)** | " + " | ".join(
        f"**{v['median']:.2f}x** ({v['min']:.2f}-{v['max']:.2f})" for v in ratios.values()) + " |")
for tokens in sorted({b["tokens"] for b in block}):
    runs = [b for b in block if b["tokens"] == tokens]
    lines += [f"\n**One block, M = {tokens:,}** ({len(runs)} runs; ms, median of all rounds, range of per-run medians)\n",
              "| block | ms | vs bf16 (per run) |", "|---|---|---|"]
    for k in runs[0]["raw_ms"]:
        pooled = [v for b in runs for v in b["raw_ms"][k]]
        per_run = [statistics.median(b["raw_ms"][k]) for b in runs]
        sp = [statistics.median(b["raw_ms"]["bf16 (port)"]) / statistics.median(b["raw_ms"][k]) for b in runs]
        out["block"].setdefault(str(tokens), {})[k] = dict(median_ms=statistics.median(pooled), run_min=min(per_run),
                                                           run_max=max(per_run), speedup_median=statistics.median(sp),
                                                           speedup_min=min(sp), speedup_max=max(sp))
        lines.append(f"| {k} | {statistics.median(pooled):.1f} ({min(per_run):.1f}-{max(per_run):.1f}) | "
                     f"{statistics.median(sp):.2f}x ({min(sp):.2f}-{max(sp):.2f}) |")
    out["block"][str(tokens)]["compile_bit_identical"] = all(b["compile_bit_identical"] for b in runs)
temps = [(g.get("celsius_start"), g.get("celsius_end")) for g in gemm + block]
power = sorted({(g["sysinfo"]["power_source"], g["sysinfo"]["power_mode"]) for g in gemm + block})
lines.append("\nSoC die temperature at start / end of each run: " + ", ".join(f"{a}/{b}" for a, b in temps)
             + f" C. Power: {power}.")
out["temps"], out["power"] = temps, power
(d / "summary.json").write_text(json.dumps(out, indent=1))
print("\n".join(lines))
