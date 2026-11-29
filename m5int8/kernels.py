"""int8 x int8 -> int32 GEMMs on the Apple M5 GPU's Neural Accelerators (Metal 4 `mpp::tensor_ops::matmul2d`),
called from MLX through `mx.fast.metal_kernel`, plus the fused kernels that feed them.

How each linear y = W x is computed:

    y = (W H)(H x),   H = block-diagonal orthonormal Hadamard, 64 wide (its own inverse)

* W H is rounded to int8 once, one step per output row (`table`).
* H x is formed per call inside the kernel that produces x (norm + modulation, attention output, SwiGLU gate),
  with one step per token row (the exact peak of the rotated row). The rotation spreads outlier channels over
  their 64-channel block, which is what makes one step per row enough.
* The int32 sums are exact. The epilogue scales them back to float and either writes float16, or (for the two
  linears that end a sub-layer) adds gate * product straight into a float32 residual stream.

Extracted from the author's MiniMax-H3-Image engine (`h3_fast.py`, 28 November 2026); the kernel sources are
unchanged. `float_gemm` is new: the same matmul2d harness for float16 / bfloat16, so the integer and float modes
can be compared through one code path as well as against MLX's own GEMMs.
"""
from __future__ import annotations

import re

import mlx.core as mx
import numpy as np

F16, F32, BF16 = mx.float16, mx.float32, mx.bfloat16
ROT = 64
EPS = 1e-5
HEADER = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"


def available() -> bool:
    """The integer mode only pays on GPUs with Neural Accelerators (Apple GPU generation 17, the M5 family, on).
    The kernels compile and are exact on any Metal 4 GPU; they are only fast on these."""
    generation = re.search(r"applegpu_g(\d+)", str(mx.device_info().get("architecture", "")))
    return bool(generation) and int(generation.group(1)) >= 17

# ------------------------------------------------------------------------------------------- kernels

# Walsh-Hadamard transform of one 64-wide block held as two values per lane (position = lane + 32 * e): the
# stage for position bit 5 runs inside the lane, those for bits 0-4 exchange values across the simdgroup.
_BUTTERFLY = """
            {
                const float lo = v[0];
                v[0] = lo + v[1];
                v[1] = lo - v[1];
            }
            for (ushort bit = 1; bit < 32; bit <<= 1) {
                const bool upper = (lane & bit) != 0;
                for (int e = 0; e < 2; e++) {
                    const float other = simd_shuffle_xor(v[e], bit);
                    v[e] = upper ? other - v[e] : v[e] + other;
                }
            }
"""

# One simdgroup per token row: PROLOGUE (row-wide quantities), then twice over the row's 64-wide blocks, LOAD
# two values per lane and rotate them; the first time for the row's peak, the second to round to int8.
# Rows past the last token (padding up to the GEMM tile) are zero.
_ROTQ = """
    const uint lane = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const int M = dims[0];
    const int K = dims[1];
    const size_t qbase = size_t(row) * K;
    if (int(row) >= M) {
        for (int k = lane; k < K; k += 32) { xq[qbase + k] = 0; }
        return;
    }
    PROLOGUE
    float v[2];
    float peak = 0;
    for (int block = 0; block < K / 64; block++) {
        const int at = block * 64 + lane;
        for (int e = 0; e < 2; e++) { const int j = at + 32 * e; v[e] = LOAD; }
        BUTTERFLY
        peak = max(peak, max(metal::abs(v[0]), metal::abs(v[1])));
    }
    const float step = max(simd_max(peak) * 0.125f / 127.0f, 1e-20f);
    const float inv = 0.125f / step;
    for (int block = 0; block < K / 64; block++) {
        const int at = block * 64 + lane;
        for (int e = 0; e < 2; e++) { const int j = at + 32 * e; v[e] = LOAD; }
        BUTTERFLY
        for (int e = 0; e < 2; e++) {
            xq[qbase + at + 32 * e] = int8_t(clamp(metal::rint(v[e] * inv), -127.0f, 127.0f));
        }
    }
    if (lane == 0) { sx[row] = step; }
"""

# x: residual stream (float32). RMS norm, then the row's AdaLN scale (with the norm weight folded in) and shift.
_NORM_PROLOGUE = """
    const size_t base = size_t(row) * K;
    const size_t cb = size_t(combo[row]) * K;
    float acc = 0;
    for (int k = lane; k < K; k += 32) { const float f = x[base + k]; acc += f * f; }
    const float rinv = metal::precise::rsqrt(simd_sum(acc) / float(K) + 1e-5f);
"""
_NORM_LOAD = "x[base + j] * rinv * gain[cb + j] + shift[cb + j]"

# o: attention output as MLX's kernel leaves it, (heads, tokens, 128).
_HEADS_PROLOGUE = "const size_t tokens = size_t(dims[0]);"
_HEADS_LOAD = "float(o[(size_t(j / 128) * tokens + row) * 128 + (j % 128)])"

# u: the feed-forward's first product, (tokens, 2 K): value | gate. SwiGLU in float32.
_GATE_PROLOGUE = "const size_t base = size_t(row) * 2 * K;"
_GATE_LOAD = "swiglu(float(u[base + j]), float(u[base + K + j]))"
_GATE_HEADER = """
inline float swiglu(float value, float gate) { return value * gate / (1.0f + metal::precise::exp(-gate)); }
"""


def _gemm_source(tm: int, tn: int, sg: int, residual: bool) -> str:
    """The int8 product of one tm x tn tile. residual: the product, scaled by the row's AdaLN gate, is added to
    the float32 stream `h`; otherwise it is written as float16, saturating at float16's largest finite value
    (the bf16 release cannot overflow there; in H3 the measured peaks are under 2,300)."""
    store = ("out[size_t(m) * N + n] = h[size_t(m) * N + n] + float(cT[i]) * (sx[m] * rg[size_t(combo[m]) * N + n]);"
             if residual else "out[size_t(m) * N + n] = half(clamp(float(cT[i]) * (sx[m] * rn[n]), -65504.0f, 65504.0f));")
    return f"""
    const int M = sx_shape[0];
    const int K = xq_shape[1];
    const int N = wq_shape[0];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        {tm}, {tn}, static_cast<int>(metal::dynamic_extent), false, true, true);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg}>> op;
    auto A = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        (device int8_t*)xq, metal::dextents<int32_t, 2>(K, xq_shape[0]));
    auto B = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        (device int8_t*)wq, metal::dextents<int32_t, 2>(K, N));
    const int m0 = threadgroup_position_in_grid.x * {tm};
    const int n0 = threadgroup_position_in_grid.y * {tn};
    auto tA = A.template slice<metal::dynamic_extent, {tm}>(0, m0);
    auto tB = B.template slice<metal::dynamic_extent, {tn}>(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    op.run(tA, tB, cT);
    const ushort cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < {tm * tn // (32 * sg)}; ++i) {{
        if (i < cap && cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (m < M) {{
                {store}
            }}
        }}
    }}
"""


# Per (token, head): RMS norm over the head's 128 values, the norm weight, then the 3-axis RoPE on the first 96
# (pairs j, j + 48), for q and for k; v is copied. All three land as (heads, tokens, 128), the layout MLX's
# attention kernel reads, so nothing is transposed afterwards. Four values per lane.
_HEADNORM_ROPE = """
    const uint lane = thread_position_in_grid.x;
    const uint group = thread_position_in_grid.y;
    const int M = dims[0];
    const int H = dims[1];
    const size_t row = size_t(group / H);
    const size_t head = size_t(group % H);
    const size_t width = size_t(H) * 128;
    const size_t dst = (head * M + row) * 128;
    const size_t rb = row * 96;
    const uint j0 = lane * 4;
    const bool rotated = j0 < 96;
    const uint p0 = j0 < 48 ? j0 + 48 : j0 - 48;
    const float sign = j0 < 48 ? -1.0f : 1.0f;
    for (int part = 0; part < 2; part++) {
        const size_t src = row * 3 * width + part * width + head * 128;
        float own[4];
        float acc = 0;
        for (int i = 0; i < 4; i++) {
            own[i] = float(qkv[src + j0 + i]);
            acc += own[i] * own[i];
        }
        const float inv = metal::precise::rsqrt(simd_sum(acc) / 128.0f + 1e-5f);
        for (int i = 0; i < 4; i++) {
            float value = own[i] * inv * float(wn[part * 128 + j0 + i]);
            if (rotated) {
                const float partner = float(qkv[src + p0 + i]) * inv * float(wn[part * 128 + p0 + i]);
                value = value * float(cs[rb + j0 + i]) + sign * partner * float(sn[rb + j0 + i]);
            }
            if (part == 0) { q[dst + j0 + i] = half(value); } else { k[dst + j0 + i] = half(value); }
        }
    }
    const size_t src = row * 3 * width + 2 * width + head * 128;
    for (int i = 0; i < 4; i++) { v[dst + j0 + i] = qkv[src + j0 + i]; }
"""


class Kernels:
    """The Metal kernels, compiled and run once on a few values so a GPU or OS that cannot build them is found
    before any weight is read. tile: the GEMM tile as (rows, columns, simdgroups). Every tile gives the same
    values; which is quickest depends on the token count, see `m5int8.h3.FastDiT.TILES`."""

    def __init__(self, tile=(64, 64, 2)):
        self.tm, self.tn, self.sg = tile
        k = mx.fast.metal_kernel

        def rotq(name, inputs, prologue, load, header=""):
            source = (_ROTQ.replace("PROLOGUE", prologue).replace("LOAD", load).replace("BUTTERFLY", _BUTTERFLY))
            return k(name=name, input_names=inputs + ["dims"], output_names=["xq", "sx"], source=source, header=header)

        self._norm = rotq("h3_norm_rotq", ["x", "gain", "shift", "combo"], _NORM_PROLOGUE, _NORM_LOAD)
        self._heads = rotq("h3_heads_rotq", ["o"], _HEADS_PROLOGUE, _HEADS_LOAD)
        self._gate = rotq("h3_gate_rotq", ["u"], _GATE_PROLOGUE, _GATE_LOAD, _GATE_HEADER)
        self._gemm = k(name=f"h3_gemm_i8_{self.tm}_{self.tn}_{self.sg}", input_names=["xq", "wq", "sx", "rn"],
                       output_names=["out"], source=_gemm_source(self.tm, self.tn, self.sg, False), header=HEADER)
        self._gemm_add = k(name=f"h3_gemm_i8_add_{self.tm}_{self.tn}_{self.sg}",
                           input_names=["xq", "wq", "sx", "rg", "combo", "h"], output_names=["out"],
                           source=_gemm_source(self.tm, self.tn, self.sg, True), header=HEADER)
        self._headnorm = k(name="h3_headnorm_rope", input_names=["qkv", "wn", "cs", "sn", "dims"],
                           output_names=["q", "k", "v"], source=_HEADNORM_ROPE)

    def padded(self, m: int) -> int:
        return -(-m // self.tm) * self.tm

    def _rotq(self, kernel, inputs, m, width):
        mp = self.padded(m)
        dims = mx.array([m, width], dtype=mx.int32)
        return kernel(inputs=[*inputs, dims], grid=(32, mp, 1), threadgroup=(32, 1, 1),
                      output_shapes=[(mp, width), (m,)], output_dtypes=[mx.int8, F32])

    def norm_rotq(self, x, gain, shift, combo):
        """x (tokens, K) float32 -> rotated int8 rows of norm(x) * gain[combo] + shift[combo], step per row."""
        return self._rotq(self._norm, [x, gain, shift, combo], *x.shape)

    def heads_rotq(self, o, m):
        """o (heads, tokens, 128) float16 -> rotated int8 rows (tokens, heads * 128), step per row."""
        return self._rotq(self._heads, [o], m, o.size // m)

    def gate_rotq(self, u):
        """u (tokens, 2 K) float16, value | gate -> rotated int8 rows of value * silu(gate), step per row."""
        return self._rotq(self._gate, [u], u.shape[0], u.shape[1] // 2)

    def _grid(self, xq, n):
        return dict(grid=(32 * self.sg * (xq.shape[0] // self.tm), n // self.tn, 1), threadgroup=(32 * self.sg, 1, 1))

    def gemm(self, xq, sx, table):
        """(tokens, N) float16."""
        wq, rn = table
        n = wq.shape[0]
        return self._gemm(inputs=[xq, wq, sx, rn], output_shapes=[(sx.shape[0], n)], output_dtypes=[F16],
                          **self._grid(xq, n))[0]

    def gemm_add(self, xq, sx, wq, rg, combo, h):
        """h + gate * (W x): the float32 stream after this sub-layer. rg: (combos, N) = gate * row step."""
        n = wq.shape[0]
        return self._gemm_add(inputs=[xq, wq, sx, rg, combo, h], output_shapes=[(sx.shape[0], n)],
                              output_dtypes=[F32], **self._grid(xq, n))[0]

    def headnorm_rope(self, qkv, wn, cs, sn):
        """qkv (tokens, 3 * heads * 128) float16; wn (2, 128) the q and k norm weights; cs, sn (tokens, 96).
        -> q, k, v as (1, heads, tokens, 128) float16."""
        m = qkv.shape[0]
        heads = qkv.shape[1] // (3 * 128)
        dims = mx.array([m, heads], dtype=mx.int32)
        shape = (1, heads, m, 128)
        return self._headnorm(inputs=[qkv, wn, cs, sn, dims], grid=(32, m * heads, 1), threadgroup=(32, 1, 1),
                              output_shapes=[shape] * 3, output_dtypes=[F16] * 3)


# ------------------------------------------------------------------------------------------- weight tables

_HADAMARD = None


def hadamard():
    global _HADAMARD
    if _HADAMARD is None:
        h = np.array([[1.0]])
        while h.shape[0] < ROT:
            h = np.block([[h, h], [h, -h]])
        _HADAMARD = mx.array((h * ROT ** -0.5).astype(np.float32))
    return _HADAMARD


def table(weight):
    """weight (N, K) -> (int8 (N, K) of the rotated rows, float32 step per row)."""
    w = weight.astype(F32)
    n, k = w.shape
    v = (w.reshape(n, k // ROT, ROT) @ hadamard()).reshape(n, k)
    rn = mx.maximum(mx.abs(v).max(axis=1) / 127.0, 1e-20)
    wq = mx.round(v / rn[:, None]).astype(mx.int8)
    return wq, rn


# ------------------------------------------------------------------------------------------- float matmul2d

def _float_gemm_source(tm: int, tn: int, sg: int, ctype: str) -> str:
    """The same matmul2d tile as the int8 kernel, on float16 or bfloat16 operands with float accumulators,
    written back in the operand type. No scale epilogue (a float GEMM needs none)."""
    return f"""
    const int M = dims[0];
    const int K = x_shape[1];
    const int N = w_shape[0];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        {tm}, {tn}, static_cast<int>(metal::dynamic_extent), false, true, true);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg}>> op;
    auto A = metal::tensor<device {ctype}, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        (device {ctype}*)x, metal::dextents<int32_t, 2>(K, x_shape[0]));
    auto B = metal::tensor<device {ctype}, metal::dextents<int32_t, 2>, metal::tensor_inline>(
        (device {ctype}*)w, metal::dextents<int32_t, 2>(K, N));
    const int m0 = threadgroup_position_in_grid.x * {tm};
    const int n0 = threadgroup_position_in_grid.y * {tn};
    auto tA = A.template slice<metal::dynamic_extent, {tm}>(0, m0);
    auto tB = B.template slice<metal::dynamic_extent, {tn}>(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    const ushort cap = cT.get_capacity();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < {tm * tn // (32 * sg)}; ++i) {{
        if (i < cap && cT.is_valid_element(i)) {{
            auto idx = cT.get_multidimensional_index(i);
            const int n = n0 + idx[0];
            const int m = m0 + idx[1];
            if (m < M) {{ out[size_t(m) * N + n] = {ctype}(cT[i]); }}
        }}
    }}
"""


class FloatGemm:
    """y = x @ w.T through matmul2d for float16 or bfloat16. x must have padded(m) rows (zeros past m)."""

    def __init__(self, dtype=F16, tile=(64, 64, 2)):
        self.dtype, (self.tm, self.tn, self.sg) = dtype, tile
        ctype = {F16: "half", BF16: "bfloat"}[dtype]
        self._k = mx.fast.metal_kernel(name=f"mpp_gemm_{ctype}_{self.tm}_{self.tn}_{self.sg}",
                                       input_names=["x", "w", "dims"], output_names=["out"],
                                       source=_float_gemm_source(self.tm, self.tn, self.sg, ctype), header=HEADER)

    def padded(self, m: int) -> int:
        return -(-m // self.tm) * self.tm

    def __call__(self, x, w, m):
        n = w.shape[0]
        return self._k(inputs=[x, w, mx.array([m, n], dtype=mx.int32)],
                       grid=(32 * self.sg * (x.shape[0] // self.tm), n // self.tn, 1), threadgroup=(32 * self.sg, 1, 1),
                       output_shapes=[(m, n)], output_dtypes=[self.dtype])[0]
