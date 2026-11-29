# int8 GEMMs on the Apple M5 Neural Accelerators, from MLX

On the M5 GPU, Metal 4's `matmul2d` tensor op runs **int8 × int8 → int32 at about twice the rate of float16 or
bfloat16**. MLX's float GEMMs already run on the same Neural Accelerators, but MLX has no integer GEMM:
`mx.matmul` rejects int8 operands, and its 8-bit quantized matmul dequantizes weights and multiplies in float.
This repository has:

- `bench/gemm.py`: a standalone microbenchmark (MLX + numpy, no model files, about two minutes) of MLX's bf16,
  fp16 and 8-bit-quantized GEMMs against `matmul2d` on fp16, bf16 and int8, at the four linear-layer shapes of
  MiniMax-H3-Image, a 33 B diffusion transformer.
- `m5int8/`: the kernels, called from MLX through `mx.fast.metal_kernel`: an int8 GEMM with a per-row/per-column
  scale epilogue, and the fused kernels that feed it. Also an int8 engine for MiniMax-H3-Image's 50 transformer
  blocks, built on the author's open MLX port.
- `bench/block.py`: one H3 transformer block at its real shapes with random weights, bf16 against int8.
- `quality/`: an objective quality check of the int8 transformer against the bf16 release and a strict float32
  reference. It needs the model weights, which are not included here.

All numbers below were measured for this repository on one machine on 28 November 2026. Raw JSON is in
`results/m5max-2026-11-28/`.

| | |
|---|---|
| Machine | MacBook Pro `Mac17,6`, Apple M5 Max, 32-core GPU (`applegpu_g17s`), 36 GB |
| OS | macOS 26.7.2 (25G332), Metal 4 |
| Software | MLX 0.32.5, Python 3.12.13, `minimax-h3-image-mlx` 0.1.0 at `ef7f9f8` |
| Power | Energy mode Automatic. The timing of record ran **on battery**; a repeat on AC is in `results/m5max-2026-11-28-ac/` |

## 1. The hardware observation

`bench/run_all.sh` ran three repeats per size, each in a fresh process, with the SoC idled back to 50 °C before
every run (it reaches 70–73 °C within a minute of load). Within a run, the paths are interleaved in a random
order in each of 4 rounds. Each cell is the median TFLOPS (2MKN / time) over all 12 rounds; the range in brackets
spans the per-run medians.

**M = 4,326 tokens (a 2048 × 2048 canvas)**

| path | qkv 5376→21504 | out 7168→5376 | ff0 5376→28672 | ff2 14336→5376 |
|---|---|---|---|---|
| MLX bf16 (`x @ w.T`) | 45.6 (44–46) | 37.4 (37–37) | 38.9 (38–39) | 31.3 (31–32) |
| MLX fp16 | 44.9 (44–46) | 36.8 (36–37) | 37.3 (36–38) | 30.7 (31–31) |
| MLX 8-bit quantized (`quantized_matmul`, bf16 activations) | 47.3 (46–47) | 37.7 (37–39) | 36.8 (35–38) | 36.8 (36–38) |
| `matmul2d` bf16, 256×64 tile | 48.6 (48–49) | 40.5 (40–41) | 40.9 (40–42) | 28.8 (24–32) |
| `matmul2d` fp16, 256×64 tile | 48.3 (47–49) | 39.1 (38–40) | 39.3 (39–40) | 26.4 (17–31) |
| **`matmul2d` int8×int8→int32, 256×64 tile** | **93.4 (93–94)** | **85.3 (85–86)** | **83.8 (82–84)** | **72.3 (71–73)** |
| `matmul2d` int8, 64×64 tile | 87.5 (85–89) | 78.9 (79–80) | 79.2 (77–80) | 61.5 (56–62) |
| **int8 ÷ best MLX float, per run** | **2.03× (2.01–2.07)** | **2.29× (2.27–2.31)** | **2.14× (2.12–2.15)** | **2.32× (2.25–2.32)** |

**M = 16,614 tokens (4096 × 4096)**: int8 at 61–93 TFLOPS against 35–43 for MLX bf16. Per run, the int8 ÷ best
MLX float ratio was 2.10× / 2.25× / 2.08× on qkv / out / ff0 and **1.76× (1.66–1.88) on ff2**, the long-K product,
where int8 dropped the most from run to run. The full table is in `results/m5max-2026-11-28/summary.json`.

**Repeated on AC power** (`results/m5max-2026-11-28-ac/`, same script): int8 ÷ best MLX float per run was 2.02× /
2.29× / 2.14× / 2.47× at M = 4,326 and 2.14× / 2.12× / 2.09× / 1.79× at M = 16,614. The block speedups were 1.88×
(2048²) and 1.53× (4096²). Battery and AC agree within the run-to-run spread.

What this shows:

- **Every float route stops at about 50 TFLOPS.** That holds for MLX's own kernels, for `matmul2d` on fp16 or
  bf16, and for MLX's 8-bit quantized GEMM, which only saves weight bandwidth and does not help at these
  compute-bound sizes. Only the integer mode goes past it.
- **The int8 rate counts the kernel's whole epilogue.** The timed kernel is the one the engine uses: it scales the
  int32 sums per row and per column and writes float16. Correctness is checked before timing: the int8 path must
  equal numpy's integer product exactly, or the script refuses to time it.
- **ff2's lower absolute rate comes from its shape, not from heat.** In each run it is timed last, when the SoC is
  hottest. A control run with the shapes reversed (`results/.../order-check/`) still gave int8 72 vs MLX bf16
  33 TFLOPS on ff2, and the qkv rate fell to 82 when it came last. Absolute TFLOPS on this laptop depend on
  thermal state by about ±10 %. The ratios within a round do not.
- **Not measured here:** Macs before the M5. In the author's earlier measurement on an M4 Pro (Mac mini), every
  format ran at 7.0–7.5 TFLOPS, so int8 gave nothing there. That figure was not re-measured for this repository.

## 2. Method

For each linear layer y = W x:

    y = (W H)(H x),     H = block-diagonal orthonormal Hadamard, 64 wide (H·H = I, so the product is unchanged)

- **Weights.** W H is rounded to int8 once, with one float32 step per output row (`m5int8.kernels.table`). For all
  50 H3 blocks this takes about a minute and 18 GB on disk.
- **Activations.** H x is rotated and rounded inside the kernel that produces x, with one step per token row: the
  exact absolute peak of the rotated row ÷ 127. The rotation spreads outlier channels across their 64-channel
  block. That is what lets a single scale per token work. The rotation is a 64-point Walsh–Hadamard butterfly
  held two values per SIMD lane, using `simd_shuffle_xor`.
- **Product.** `mpp::tensor_ops::matmul2d` on int8 × int8 → int32 into a cooperative destination tensor. Tiles are
  64×64 on 2 simdgroups up to 8,192 tokens and 256×64 on 8 above that. The epilogue multiplies by
  row step × column step and writes float16, saturating at ±65504.
- **Five fused kernels** carry everything around the products:
  1. RMS norm + AdaLN modulation + rotate + quantize
  2. per-head QK RMS norm + 3-axis RoPE, writing MLX's attention layout directly
  3. attention output → rotate + quantize
  4. SwiGLU + rotate + quantize
  5. residual add in the GEMM epilogue (stream += gate · product)
- **float32 residual stream.** The release keeps the stream in bf16. In H3 the stream reaches about 3×10⁷ (author's
  development log), where a bf16 step is about 1.3×10⁵, so small block updates are rounded away. A float32 stream recovers part of what the int8
  rounding loses.
- **Attention stays as MLX's fp16 `scaled_dot_product_attention`.** The other operations of the release block are
  unchanged. Only the four block linears go through int8; the input projection, output heads and VAE do not.

## 3. Speed

**One block, real shapes, random weights** (`bench/block.py`, three cooled runs, 5 rounds each; ms):

| | 2048² (4,326 tokens) | 4096² (16,614 tokens) |
|---|---|---|
| bf16 block (the port's arithmetic) | 112.3 (107–118) | 599.3 (592–606) |
| bf16 + `mx.compile` (bit-identical output) | 106.6 (96–114), 1.08× | 564.7 (556–588), 1.07× |
| **int8 block** | **59.5 (53–63), 1.88× (1.88–2.01 per run)** | **398.8 (391–412), 1.51× (1.47–1.52)** |

At 4096², attention is about 40 % of the bf16 block (author's development log) and gets no faster, so the gain is capped near 1.5×.

**End to end, six denoising steps at 2048²** (`quality/e2e.py`, 32 renders per engine, back to back and not cooled
between, power not held constant (battery, then AC); the six transformer passes plus text embedding, with the text
encoder's output cached and the VAE excluded; `results/m5max-2026-11-28/e2e-renders.jsonl`):

| | median s (range) | vs bf16, same prompt and seed |
|---|---|---|
| bf16 release | 45.9 (43.6–48.3) | |
| **int8** | **24.0 (22.1–26.0)** | **1.93× (1.74–2.10)** |
| strict float32 (reference only) | 150.9 (145.0–157.5) | 0.30× |

These ran in long uninterrupted batches, so they are not of the same standard as the cooled block numbers, but they
agree with them.

The baseline is the author's own bf16 MLX port (`minimax-h3-image-mlx`), not an official runtime. Its GEMMs are
MLX's, which already run on the Neural Accelerators at the float rate (above), so it is not a weak baseline. It is
still the only one compared.

## 4. Quality

int8 is not bit-exact and does not try to be. The question this section answers is whether int8 sits as close to
the model as the bf16 release does. The reference is the same model in **strict float32**: weights cast block by
block, `MLX_ENABLE_TF32=0`.

> On the M5, MLX computes float32 GEMMs in TF32 by default: relative error 7.7×10⁻⁴ against float64 at K = 1024,
> versus 4×10⁻⁷ with `MLX_ENABLE_TF32=0`. A "float32" reference that leaves it on is not one. The author's earlier
> evaluation of this engine had that flaw; everything here was redone with TF32 off.

### 4a. One step at a time, teacher-forced (`quality/teacher.py`)

Each engine gets the float32 model's own inputs at every step, so each error is one step's worth, without the
chaos that amplifies it over the six steps. Two cases at 2048², seed 101: portrait (4,317 tokens) and poster
(4,299). The script's block loop reproduces the port's own float32 pass exactly (difference 0.0).

Velocity error of a whole 50-block pass against float32, ‖v − v₃₂‖ / ‖v₃₂‖:

| step | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| portrait: bf16 | 1.41 % | 2.51 % | 1.48 % | 0.79 % | 0.71 % | 0.82 % |
| portrait: int8 | 1.60 % | 2.87 % | 1.63 % | 0.94 % | 0.90 % | 1.04 % |
| poster: bf16 | 3.68 % | 5.61 % | 2.43 % | 1.42 % | 0.93 % | 1.08 % |
| poster: int8 | 3.93 % | **5.17 %** | 3.01 % | 1.77 % | 1.15 % | 1.36 % |

int8 is 1.08–1.27× as far from float32 as bf16 in 11 of 12 passes, and closer in one. Summed over the six steps,
it is 16 % further on the portrait and 8 % further on the poster.

Per block, measured as the error of what the block adds to the stream: int8 is a nearly constant 1.3–1.4 %
(median), with the worst block at 2.95 %. bf16 varies more, from 1.1 to 1.5 % in the median, but in the last
blocks (39–48) it is up to 3.6× more accurate than int8. **int8's error concentrates in the final blocks,
relative to bf16.** That is where to look first for a fix (mixed precision per block).

### 4b. End to end: 16 prompts × 2 seeds (`quality/e2e.py`, `quality/score.py`)

16 prompts (`quality/prompts/`, chosen to stress hair, fur, glass, hands, text, fine texture) × seeds 101 and 202,
2048², six steps, rendered by bf16, int8 and strict float32 from the same text encoding and noise, decoded by the
same float32 VAE. Per-case numbers are in `results/quality-e2e.csv`.

Read this table with one fact in mind: **bf16 itself lands only about 21 dB from float32.** Six steps amplify a
~1 % per-pass difference into a visibly different rendering of the same seed (different strands of hair, a shifted
fold). Image distance to float32 therefore measures how far each engine's trajectory drifts, not visible damage.
The question is whether int8 drifts further than bf16 does.

| median over 32 cases (range) | bf16 → fp32 | int8 → fp32 | int8 → bf16 |
|---|---|---|---|
| PSNR, dB | 21.3 (14.4–34.8) | 20.5 (14.0–33.0) | 19.9 (13.5–32.4) |
| SSIM | 0.874 (0.56–0.99) | 0.860 (0.49–0.98) | 0.844 (0.55–0.98) |
| worst 256² tile PSNR, dB | 12.7 (8.0–26.8) | 12.7 (8.1–24.1) | |
| latent relative error | 18.5 % (5–44) | 19.0 % (6–50) | 22.3 % (6–49) |

- **int8 drifts slightly further than bf16, by 0.32 dB PSNR in the median case** (mean −0.32, s.d. 2.1 dB). int8
  was closer to float32 than bf16 in 12 of 32 cases and farther in 20. With a sign test, p = 0.22: on this sample
  the gap is not distinguishable from zero, and it is not evidence that the two are equal either.
- **Where int8 loses most:** hair-101 (−5.0 dB), macro-101 (−4.9), hair-202 (−3.7), landscape-202 (−2.7) and
  signage-202 (−2.3). Fine, high-frequency structure is where its extra per-pass error shows up as drift.
- **No blur, no colour shift.** High-frequency energy relative to bf16 is 1.006 (0.90–1.12), Laplacian energy 1.002;
  float32's is 0.994. Mean brightness differs from bf16 by +0.1 of 255 in the median case (−1.5 to +2.1).
- **Lettering is int8's clear loss.** On the 10 lettering cases (page, painting, poster, signage, street × 2 seeds),
  Apple Vision OCR against the prompt's exact strings:

  | | characters | words | whole phrases |
  |---|---|---|---|
  | bf16 | 0.677 | 0.603 | 0.514 |
  | **int8** | 0.674 | 0.574 | **0.386** |
  | float32 | 0.658 | 0.593 | 0.416 |

  Characters are equal. Whole phrases read correctly drop from 51 % to 39 %: int8 was lower on 4 cases (page ×2,
  signage-202, street-202), equal on 6 and higher on none. Float32 also scores below bf16 (0.42), so part of this
  is sampling noise on 10 cases, but the direction for int8 is consistent and is the result to take away. The two
  painting cases read 0 for every engine (OCR does not find the brushed lettering) and carry no information.

## 5. What failed

These are from the author's development log for the H3 engine and were **not re-measured** for this repository:

- **int8 attention** (int8 QKᵀ, then int8 P·V): correct, but no faster at 2048² and slower at 4096². Attention
  kernels work on small register fragments, and in that regime every operand type runs at roughly the float rate.
- **64×64 attention tiles through threadgroup memory**: the score product got faster, but the softmax and value
  product through threadgroup memory cost more than the gain.
- **int8 × int4 weight planes**: `matmul2d` on int8 × int4 runs at the int8 rate, so splitting a weight into two
  4-bit planes doubles the cost.
- **int8 activations with one scale per token and no rotation**: several dB further from float than with the
  rotation.
- **Skipping or reusing work across steps** (skipping negligible attention tiles, reusing blocks from the previous
  step, a half-resolution first step): H3's attention is diffuse, and its six steps change too much between each
  other for any of these to hold.

## 6. Limits

- **M5 only.** The kernels compile and are exact on any Metal 4 GPU, but only the M5 family (Apple GPU generation
  17) has the faster integer rate. `m5int8.kernels.available()` checks for it. Only one M5 Max (32-core GPU) was
  measured; the M5 and M5 Pro were not.
- **One baseline**, the author's own port. See section 3.
- **Thermals and power.** A MacBook Pro in Automatic mode, on battery for the timing runs. Absolute TFLOPS vary by
  about ±10 % with thermal state. Ratios were taken within interleaved rounds.
- **Not bit-exact.** The int8 engine draws a different rendering of a seed than bf16 does (section 4b), so it does
  not suit workflows that need seed-for-seed reproduction of the release.
- **Text rendering is weaker** (section 4b): 39 % of phrases read exactly versus 51 % for bf16, on 10 cases.
- **Quality sample.** 32 cases, one resolution (2048²), the release's six-step schedule. 4096² quality was not
  measured.
- **Attention is untouched.** It limits the gain to about 1.5× at 4096².

## Reproduce

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install mlx==0.32.5 numpy
python -m unittest discover tests            # 10 kernel tests, no weights, seconds
python bench/gemm.py --tokens 4326           # about a minute
python bench/block.py --tokens 4326
PY=$(which python) bench/run_all.sh          # the full cooled set, about 40 minutes
python bench/summarize.py results/<tag>
```

The quality checks need the port and the weights (about 94 GB). Obtain the weights under MiniMax's licence and
check that it covers you; see "Licence".

```sh
pip install pillow "minimax-h3-image-mlx @ git+https://github.com/felix-ab/minimax-h3-image-mlx@ef7f9f8"
export H3_WEIGHTS=/path/to/MiniMax-H3-Image-MLX-bf16
python quality/teacher.py portrait 101       # about 6 minutes; builds the int8 tables on first use (18 GB)
python quality/e2e.py                        # 96 renders, about 2 hours
python quality/score.py
```

## Licence

The code is Apache-2.0 (`LICENSE`, `NOTICE`). This repository ships **no model weights and no model outputs**.
MiniMax-H3-Image's weights are under the MiniMax-H3-Image Community License Agreement. Its Applicable Territory
excludes the EU, the UK, the Republic of Korea and the USA unless MiniMax grants separate authorization, which the
author holds. Anyone running `quality/` needs their own rights to the weights. `bench/` and `tests/` use random
weights and need no model files.
