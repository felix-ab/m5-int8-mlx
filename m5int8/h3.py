"""MiniMax-H3-Image's transformer with its block linears as int8 products (the "int8 engine").

Wraps the open MLX port `minimax_h3_mlx` (github.com/felix-ab/minimax-h3-image-mlx, Apache-2.0): its `DiT` supplies
the prompt refiner, input projection, timestep tables and output heads; this module replaces only the 50
transformer blocks. Needs MiniMax's weights, which this repository does not ship (see README, "Licence").

Extracted from the author's engine (`h3_fast.py`, 28 November 2026) with the kernels moved to `kernels.py`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from .kernels import EPS, F16, F32, ROT, Kernels, table

HIDDEN, HEADS, HEAD_DIM, FF = 5376, 56, 128, 14336
FORMAT = 1

def block_tables(params: dict, i: int) -> dict:
    """One block's safetensors contents -> {"qkv.w": int8, "qkv.s": float32, ..., "norm1": ..., ...}."""
    pre = f"transformer_blocks.{i}."
    sources = dict(qkv=mx.concatenate([params[pre + f"attn.to_{n}.weight"] for n in "qkv"], axis=0),
                   out=params[pre + "attn.to_out.0.weight"], ff0=params[pre + "ff.net.0.proj.weight"],
                   ff2=params[pre + "ff.net.2.weight"])
    out = {}
    for name, weight in sources.items():
        out[name + ".w"], out[name + ".s"] = table(weight)
    out["norm1"], out["norm2"] = params[pre + "norm1.weight"], params[pre + "norm2.weight"]
    out["norm_qk"] = mx.stack([params[pre + "attn.norm_q.weight"], params[pre + "attn.norm_k.weight"]])
    mx.eval(list(out.values()))
    return out


def convert(dit_root, dest, progress=None) -> Path:
    """Write the int8 tables of all 50 blocks under `dest` (19.3 GB), once. Returns dest. Safe to interrupt:
    each file is written whole, and `meta.json` only appears when all are there."""
    dit_root, dest = Path(dit_root), Path(dest)
    meta = dest / "meta.json"
    if meta.exists() and json.loads(meta.read_text()).get("format") == FORMAT:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(50):
        target = dest / f"{i:02d}.safetensors"
        if not target.exists():
            tables = block_tables(mx.load(str(dit_root / f"blocks/{i:02d}.safetensors")), i)
            partial = dest / f"{i:02d}.partial.safetensors"
            mx.save_safetensors(str(partial), tables)
            os.replace(partial, target)
            del tables
        if progress:
            progress(i + 1)
    meta.write_text(json.dumps(dict(format=FORMAT, rotation=ROT, source=str(dit_root))))
    return dest


# ------------------------------------------------------------------------------------------- model

class FastDiT:
    """The port's `DiT` interface (`embed_text`, `t_index`, call) over int8 block tables.

    resident: keep every block's tables in memory (19.3 GB) once read. Off by default: reading each block one
    ahead of the block being computed is as fast on the M5 Max's SSD and keeps the footprint at 4.5 GB."""

    # GEMM tile by token count, measured: 64 x 64 on two simdgroups is 1.4 % quicker at 4,317 tokens (2048 x 2048),
    # 256 x 64 on eight about 2 % quicker at 16,605 (4096 x 4096). The values do not depend on it.
    TILES = ((8192, (64, 64, 2)), (None, (256, 64, 8)))

    def __init__(self, dit, tables_root, resident: bool = False, tile=None):
        self.dit, self.root, self.resident = dit, Path(tables_root), resident
        self.tile = tile  # a fixed tile for every size, or None for TILES
        self._kernels = {}
        self.kernels = self._for(0)
        self.blocks = [None] * 50
        self.coming = None
        self.timesteps = dit.timesteps
        self.dtype = dit.dtype
        self._mods = {}
        self.selftest()

    def _for(self, tokens: int):
        """The kernels whose tile suits a sequence of `tokens`."""
        tile = self.tile or next(t for limit, t in self.TILES if limit is None or tokens <= limit)
        if tile not in self._kernels:
            self._kernels[tile] = Kernels(tile)
        return self._kernels[tile]

    def embed_text(self, prompt_embeds):
        return self.dit.embed_text(prompt_embeds)

    def t_index(self, t):
        return self.dit.t_index(t)

    def selftest(self):
        """Run every kernel on a small case against the same arithmetic in arrays; raises if they disagree."""
        k = self.kernels
        m, n = 70, 2 * k.tn
        x = mx.random.normal((m, 128))
        gain, shift = mx.random.normal((2, 128)), mx.random.normal((2, 128)) * 0.1
        combo = mx.array([0] * 30 + [1] * 40, dtype=mx.int32)
        w = mx.random.normal((n, 128)) * 0.05
        wq, rn = table(w)
        xq, sx = k.norm_rotq(x, gain, shift, combo)
        y = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + EPS) * gain[combo] + shift[combo]
        want = y @ w.T
        got = k.gemm(xq, sx, (wq, rn)).astype(F32)
        h = mx.random.normal((m, n))
        rg = mx.random.normal((2, n))
        got_add = k.gemm_add(xq, sx, wq, rg * rn, combo, h)
        want_add = h + rg[combo] * want
        u = mx.random.normal((m, 256)).astype(F16)
        uq, su = k.gate_rotq(u)
        uf = u.astype(F32)
        gated = uf[:, :128] * uf[:, 128:] * mx.sigmoid(uf[:, 128:])
        w2 = mx.random.normal((n, 128)) * 0.05
        got_gate = k.gemm(uq, su, table(w2)).astype(F32)
        o = mx.random.normal((2, m, 128)).astype(F16)
        oq, so = k.heads_rotq(o, m)
        w3 = mx.random.normal((n, 256)) * 0.05
        got_heads = k.gemm(oq, so, table(w3)).astype(F32)
        want_heads = o.astype(F32).transpose(1, 0, 2).reshape(m, 256) @ w3.T

        def err(a, b):
            return float(mx.sqrt(((a - b) ** 2).sum() / (b ** 2).sum()).item())

        errors = dict(gemm=err(got, want), gemm_add=err(got_add, want_add), gate=err(got_gate, gated @ w2.T),
                      heads=err(got_heads, want_heads))
        bad = {name: e for name, e in errors.items() if not e < 0.03}
        if bad:
            raise RuntimeError(f"m5int8 kernels disagree with array arithmetic: {bad}")
        return errors

    # weights ---------------------------------------------------------------------------------------
    def _read(self, i):
        block = mx.load(str(self.root / f"{i:02d}.safetensors"))
        mx.async_eval(list(block.values()))
        return block

    def fetch(self, i):
        """Block i's tables, and block i + 1's on their way from disk (wrapping into the next pass)."""
        if self.blocks[i] is not None:
            block = self.blocks[i]
        elif self.coming is not None and self.coming[0] == i:
            block = self.coming[1]
        else:
            block = self._read(i)
        if self.resident:
            self.blocks[i] = block
        nxt = (i + 1) % 50
        if self.blocks[nxt] is None:
            self.coming = (nxt, self._read(nxt))
        else:
            self.coming = None
        return block

    def release(self):
        self.blocks = [None] * 50
        self.coming = None

    def _modulation(self, i, combos, block):
        """Per block and timestep set: gain = norm weight * (1 + scale), shift, and gate * row step, float32,
        one row per (timestep, tag) combination in `combos`."""
        key = (i, tuple(combos))
        held = self._mods.get(key)
        if held is None:
            t = mx.stack([self.dit.tables[i][tt, tag] for tt, tag in combos]).astype(F32)  # (C, 6, hidden)
            n1, n2 = block["norm1"].astype(F32), block["norm2"].astype(F32)
            held = (mx.contiguous(n1 * (1.0 + t[:, 1])), mx.contiguous(t[:, 0]), mx.contiguous(t[:, 2] * block["out.s"]),
                    mx.contiguous(n2 * (1.0 + t[:, 4])), mx.contiguous(t[:, 3]), mx.contiguous(t[:, 5] * block["ff2.s"]))
            mx.eval(held)
            self._mods[key] = held  # 50 blocks x 6 steps x 130 KB
        return held

    def attend(self, qkv, norm_qk, cos, sin):
        """The attention output for the product kernel: rotated int8 rows and their steps."""
        k = self.kernels
        q, kk, v = k.headnorm_rope(qkv, norm_qk, cos, sin)
        o = mx.fast.scaled_dot_product_attention(q, kk, v, scale=HEAD_DIM ** -0.5)
        return k.heads_rotq(o, qkv.shape[0])

    def block(self, i, block, h, combos, combo, cos, sin):
        """One transformer block on the float32 stream h (tokens, hidden)."""
        k = self.kernels
        g1, s1, rg1, g2, s2, rg2 = self._modulation(i, combos, block)
        xq, sx = k.norm_rotq(h, g1, s1, combo)
        qkv = k.gemm(xq, sx, (block["qkv.w"], block["qkv.s"]))
        oq, so = self.attend(qkv, block["norm_qk"], cos, sin)
        h = k.gemm_add(oq, so, block["out.w"], rg1, combo, h)
        xq, sx = k.norm_rotq(h, g2, s2, combo)
        u = k.gemm(xq, sx, (block["ff0.w"], block["ff0.s"]))
        uq, su = k.gate_rotq(u)
        return k.gemm_add(uq, su, block["ff2.w"], rg2, combo, h)

    # one denoising forward -------------------------------------------------------------------------
    def __call__(self, image_rows, text_h, runs, rope, step: int, target: slice, on_block=None):
        dit = self.dit
        cos, sin = rope
        image_h = mx.addmm(dit.proj_in[1], image_rows.astype(F32), dit.proj_in[0].T)
        h = mx.concatenate([text_h.astype(F32), image_h], axis=0)
        m = h.shape[0]
        self.kernels = self._for(m)
        combos = sorted({(t, tag) for _, _, t, tag in runs})
        key = {c: j for j, c in enumerate(combos)}
        combo = np.zeros(m, np.int32)
        for s, e, t, tag in runs:
            combo[s:e] = key[(t, tag)]
        combo = mx.array(combo)
        # Two blocks are in flight at a time: block i is handed to the GPU without waiting, and only then is
        # block i - 1 waited for, so the GPU never idles while Python builds the next block's kernels.
        before = None
        for i in range(50):
            block = self.fetch(i)
            h = self.block(i, block, h, combos, combo, cos, sin)
            mx.async_eval(h)
            if before is not None:
                mx.eval(before)
            before = h
            del block
            if on_block:
                mx.eval(h)
                on_block(i, h)
        mx.eval(h)
        # norm_out over the target rows, then this step's float32 head, all in float32
        t_target = runs[-1][2]
        ht = h[target]
        ht = ht * mx.rsqrt(mx.mean(mx.square(ht), axis=-1, keepdims=True) + EPS) * dit.norm_out_weight.astype(F32)
        shift, scale = dit.norm_out_table[t_target, 0].astype(F32), dit.norm_out_table[t_target, 1].astype(F32)
        ht = ht * (1.0 + scale) + shift
        weight, bias = dit.heads[step]
        return mx.addmm(bias, ht, weight.T)
