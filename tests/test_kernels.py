"""Kernel-level checks against plain array arithmetic. Needs no weights:  python -m unittest discover tests

The int8 kernels need Metal 4 tensor ops (macOS 26); they are exact on any GPU that has them and fast only on the
M5 family. Ported from the author's H3 engine tests.
"""
from pathlib import Path
import sys
import unittest

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from m5int8 import kernels as h3_fast  # noqa: E402  (same names as in the original tests)
from reference_block import apply_rope, rms_norm_torch  # noqa: E402

F16, F32 = mx.float16, mx.float32
def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rotate(x):
    n, k = x.shape
    return (x.reshape(n, k // 64, 64) @ np.asarray(h3_fast.hadamard(), np.float64)).reshape(n, k)


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.random.seed(3)
        cls.k = h3_fast.Kernels()

    def test_norm_rotq_is_the_rounded_rotation_of_the_modulated_norm(self):
        m, width = 37, 320
        x = mx.random.normal((m, width)) * 3
        gain, shift = mx.random.normal((3, width)), mx.random.normal((3, width)) * 0.2
        combo = mx.array(np.arange(m) % 3, dtype=mx.int32)
        xq, sx = self.k.norm_rotq(x, gain, shift, combo)
        xn = np.asarray(x, np.float64)
        y = xn / np.sqrt((xn ** 2).mean(-1, keepdims=True) + h3_fast.EPS)
        y = y * np.asarray(gain, np.float64)[np.asarray(combo)] + np.asarray(shift, np.float64)[np.asarray(combo)]
        v = rotate(y)
        step = np.abs(v).max(1) / 127
        self.assertLess(rel(np.asarray(sx), step), 1e-5)
        want = np.clip(np.rint(v / step[:, None]), -127, 127)
        got = np.asarray(xq[:m]).astype(np.int64)
        self.assertLessEqual(np.abs(got - want).max(), 1)  # float32 vs float64 at a rounding boundary
        self.assertLess((got != want).mean(), 1e-3)
        self.assertEqual(xq.shape[0], self.k.padded(m))
        self.assertTrue((np.asarray(xq[m:]) == 0).all())

    def test_gemm_is_the_exact_integer_product(self):
        m, width, n = 70, 192, 128
        xq = mx.random.randint(-127, 128, (self.k.padded(m), width)).astype(mx.int8)
        wq = mx.random.randint(-127, 128, (n, width)).astype(mx.int8)
        sx, rn = mx.random.uniform(0.5, 2, (m,)) * 1e-2, mx.random.uniform(0.5, 2, (n,)) * 1e-2
        got = np.asarray(self.k.gemm(xq, sx, (wq, rn)).astype(F32), np.float64)
        exact = np.asarray(xq[:m]).astype(np.int64) @ np.asarray(wq).astype(np.int64).T
        want = exact * np.asarray(sx, np.float64)[:, None] * np.asarray(rn, np.float64)[None]
        self.assertLess(np.abs(got - want).max() / np.abs(want).max(), 2e-3)  # float16 output

    def test_gemm_add_puts_the_gated_product_into_the_stream(self):
        m, width, n = 70, 192, 128
        xq = mx.random.randint(-127, 128, (self.k.padded(m), width)).astype(mx.int8)
        wq = mx.random.randint(-127, 128, (n, width)).astype(mx.int8)
        sx, rg = mx.random.uniform(0.5, 2, (m,)) * 1e-3, mx.random.normal((2, n))
        combo = mx.array(np.arange(m) % 2, dtype=mx.int32)
        h = mx.random.normal((m, n))
        got = np.asarray(self.k.gemm_add(xq, sx, wq, rg, combo, h), np.float64)
        exact = np.asarray(xq[:m]).astype(np.int64) @ np.asarray(wq).astype(np.int64).T
        want = np.asarray(h, np.float64) + exact * np.asarray(sx, np.float64)[:, None] * np.asarray(rg, np.float64)[np.asarray(combo)]
        self.assertLess(rel(got, want), 1e-6)

    def test_linear_through_tables_approximates_the_float_product(self):
        m, width, n = 50, 256, 192
        x, w = mx.random.normal((m, width)), mx.random.normal((n, width)) * 0.05
        gain, shift = mx.ones((1, width)), mx.zeros((1, width))
        combo = mx.zeros((m,), dtype=mx.int32)
        xq, sx = self.k.norm_rotq(x, gain, shift, combo)
        got = self.k.gemm(xq, sx, h3_fast.table(w)).astype(F32)
        xn = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + h3_fast.EPS)
        self.assertLess(rel(got, xn @ w.T), 0.02)

    def test_gate_rotq_is_swiglu(self):
        m, width, n = 33, 128, 64
        u = mx.random.normal((m, 2 * width)).astype(F16)
        w = mx.random.normal((n, width)) * 0.05
        uq, su = self.k.gate_rotq(u)
        got = self.k.gemm(uq, su, h3_fast.table(w)).astype(F32)
        uf = u.astype(F32)
        want = (uf[:, :width] * uf[:, width:] * mx.sigmoid(uf[:, width:])) @ w.T
        self.assertLess(rel(got, want), 0.02)

    def test_headnorm_rope_matches_the_port(self):
        m, heads = 21, 3
        qkv = mx.random.normal((m, 3 * heads * 128)).astype(F16)
        wn = mx.random.uniform(0.5, 1.5, (2, 128))
        angle = mx.random.uniform(-3, 3, (m, 96))
        cos, sin = mx.cos(angle), mx.sin(angle)
        q, k, v = self.k.headnorm_rope(qkv, wn, cos, sin)
        f = qkv.astype(F32).reshape(m, 3, heads, 128)
        for part, got in ((0, q), (1, k)):
            want = apply_rope(rms_norm_torch(f[:, part], wn[part], h3_fast.EPS), cos, sin)
            self.assertLess(rel(got[0].transpose(1, 0, 2).astype(F32), want), 2e-3)
        self.assertTrue(mx.array_equal(v[0].transpose(1, 0, 2), qkv.reshape(m, 3, heads, 128)[:, 2]).item())

    def test_heads_rotq_reads_attention_layout(self):
        m, heads, n = 40, 2, 64
        o = mx.random.normal((heads, m, 128)).astype(F16)
        w = mx.random.normal((n, heads * 128)) * 0.05
        oq, so = self.k.heads_rotq(o, m)
        got = self.k.gemm(oq, so, h3_fast.table(w)).astype(F32)
        want = o.astype(F32).transpose(1, 0, 2).reshape(m, heads * 128) @ w.T
        self.assertLess(rel(got, want), 0.02)

    def test_gemm_saturates_instead_of_overflowing(self):
        xq = mx.full((self.k.padded(4), 64), 127, dtype=mx.int8)
        wq = mx.full((64, 64), 127, dtype=mx.int8)
        got = self.k.gemm(xq, mx.ones((4,)), (wq, mx.ones((64,))))
        self.assertTrue(bool(mx.all(got == 65504).item()))

    def test_table_round_trip(self):
        w = mx.random.normal((64, 256)) * 0.02
        wq, rn = h3_fast.table(w)
        back = rotate(np.asarray(wq, np.float64) * np.asarray(rn, np.float64)[:, None])
        self.assertLess(rel(back, np.asarray(w)), 0.015)
        self.assertEqual(int(mx.abs(wq.astype(mx.int32)).max()), 127)

    def test_float_matmul2d_matches_mlx(self):
        m, width, n = 100, 256, 128
        for dt in (F16, mx.bfloat16):
            g = h3_fast.FloatGemm(dt)
            x = mx.random.normal((g.padded(m), width)).astype(dt)
            w = mx.random.normal((n, width)).astype(dt)
            got = g(x, w, m).astype(F32)
            want = (x[:m] @ w.T).astype(F32)
            self.assertLess(rel(got, want), 4e-3)


if __name__ == "__main__":
    unittest.main()
