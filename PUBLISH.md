# Publish proposal (nothing has been published)

**Repository:** `felix-ab/m5-int8-mlx`, public, on GitHub. The name is free as of 2026-11-28.
**Description:** "int8 GEMMs on the Apple M5 Neural Accelerators from MLX: 2× the bf16 rate, with a reproducible
benchmark and an objective quality check on MiniMax-H3-Image."
**Licence:** Apache-2.0, the same as `minimax-h3-image-mlx`.

## Files to publish (everything tracked in git; `.cache/` is ignored)

| path | what |
|---|---|
| `README.md` | the write-up |
| `LICENSE`, `NOTICE` | Apache-2.0; NOTICE states what is copied and the weights' separate licence |
| `requirements.txt` | `mlx==0.32.5`, `numpy`; optional port + pillow for `quality/` |
| `m5int8/kernels.py` | Metal 4 int8 GEMM + 4 fused kernels + float `matmul2d` comparison kernel |
| `m5int8/h3.py` | the int8 engine for the 50 H3 blocks (over the public port) |
| `bench/gemm.py`, `bench/block.py`, `bench/run_all.sh`, `bench/summarize.py`, `bench/common.py` | benchmarks, no weights needed |
| `bench/reference_block.py` | the port's bf16 block, copied (same author, Apache-2.0) |
| `tests/test_kernels.py` | 10 kernel tests, no weights |
| `quality/*.py`, `quality/prompts/*.txt` | teacher-forced and end-to-end quality checks; 16 prompts written by the author |
| `tools/temps.swift`, `tools/ocr.swift` | SoC temperature (IOHID), Apple Vision OCR |
| `results/m5max-2026-11-28/` | timing of record (battery), order check, teacher-forced errors, e2e render times (`e2e-renders.jsonl`: case, engine, seconds; no images) |
| `results/m5max-2026-11-28-ac/` | the same timing set repeated on AC |
| `results/quality-e2e.{csv,json}` | end-to-end image metrics and OCR scores, per case and summarized |

## Not published, on purpose

- **No weights.** Neither the bf16 weights nor the derived int8 tables (18 GB in `.cache/`, a Model Derivative
  under MiniMax's licence).
- **No generated images.** The renders and OCR caches stay in `.cache/quality/e2e/`. Only metrics are published.
  Images would be Outputs, and comparison sheets can be added later if you want them.
- Nothing from the Imagine app beyond the kernel code, already extracted into `m5int8/`. No app code, no paths
  into `~/Developer/Imagine`, no LLM-judge panels.

## Licence check

- **This repository's code**: your own (Imagine, `h3_fast.py`) plus a copied block from your Apache-2.0 port. No
  third-party code. Metal's `MetalPerformancePrimitives` header is included at runtime from the OS and is not
  redistributed.
- **MiniMax-H3-Image Community License**: §III's notice and "Powered by" conditions apply when distributing
  MiniMax-H3-Image Works. This repository distributes none (no weights, no derivatives, no outputs). It is code
  that runs against weights the user obtains separately. The NOTICE and README name the licence and its
  territorial limit anyway, and say that users need their own rights.
- **Territory**: the licence excludes the US, EU, UK and Korea. You have told me you hold a personal licence from
  MiniMax covering your use. I have not seen it. If it has terms about publishing benchmarks or derivative code,
  check them before publishing.
- **MLX**: MIT, used as a dependency only.

## Before you push (not done)

1. Read `README.md` §4b, especially the lettering loss, and decide you are happy to publish it as written.
2. Confirm your MiniMax licence has no terms against publishing benchmarks of the model.
3. `gh repo create felix-ab/m5-int8-mlx --public --source . --push`. I will not run this without your go-ahead.

## Résumé sentences (every number is in this repository)

- Found that Metal 4's `matmul2d` runs int8 GEMMs at about twice the bf16 rate on the Apple M5's Neural Accelerators
  (93 vs 46 TFLOPS on an M5 Max), a path MLX does not expose, and wrote fused Hadamard-rotated int8 kernels that run
  the 33B MiniMax-H3-Image diffusion transformer 1.9× faster than its bf16 MLX release.
- Checked it objectively against a strict float32 reference, with no LLM judges: int8's images sit within 0.3 dB
  PSNR of bf16's distance to float32 (not significant), and the write-up reports where it loses, exact-phrase text
  rendering (39 % vs 51 %).

Sources: 93.4 / 45.6 TFLOPS in `summary.json` (qkv, M = 4,326); 1.93× end to end and 1.88× per block (README §3);
−0.32 dB median, p = 0.22, OCR phrases 0.386 / 0.514 in `results/quality-e2e.json`.
