"""MiniMax-H3-Image's transformer block in bf16, as the open MLX port computes it (the baseline everything here
is measured against). Copied from `minimax_h3_mlx` (github.com/felix-ab/minimax-h3-image-mlx, Apache-2.0,
`dit.py` and `ops.py`, same author) so the block benchmark needs no model files and no other package."""
import mlx.core as mx

F32 = mx.float32
HEADS, HEAD_DIM, EPS = 56, 128, 1e-5


def rms_norm_torch(x, weight, eps):
    xf = x.astype(F32)
    y = xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + eps)
    if weight is not None:
        y = y * weight.astype(F32)
    return y.astype(x.dtype)


def silu(x):
    xf = x.astype(F32)
    return (xf * mx.sigmoid(xf)).astype(x.dtype)


def apply_rope(x, cos, sin):
    r = cos.shape[-1]
    rot, keep = x[..., :r], x[..., r:]
    x1, x2 = rot[..., : r // 2], rot[..., r // 2:]
    rotated = mx.concatenate([-x2, x1], axis=-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return mx.concatenate([rot * c + rotated * s, keep], axis=-1)


def attention(x, w, cos, sin):
    n = x.shape[0]
    q = (x @ w["attn.to_q"].T).reshape(n, HEADS, HEAD_DIM)
    k = (x @ w["attn.to_k"].T).reshape(n, HEADS, HEAD_DIM)
    v = (x @ w["attn.to_v"].T).reshape(n, HEADS, HEAD_DIM)
    q = apply_rope(rms_norm_torch(q, w["attn.norm_q.weight"], EPS), cos, sin)
    k = apply_rope(rms_norm_torch(k, w["attn.norm_k.weight"], EPS), cos, sin)
    o = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None], k.transpose(1, 0, 2)[None], v.transpose(1, 0, 2)[None], scale=HEAD_DIM ** -0.5)
    return o[0].transpose(1, 0, 2).reshape(n, HEADS * HEAD_DIM) @ w["attn.to_out.0"].T


def feed_forward(x, w):
    value, gate = mx.split(x @ w["ff.net.0.proj"].T, 2, axis=-1)
    return (value * silu(gate)) @ w["ff.net.2"].T


def _modulate(x, runs, mods, k_shift, k_scale):
    parts = [x[s:e] * (1.0 + mods[c][k_scale]) + mods[c][k_shift] for s, e, c in runs]
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def _gate(y, runs, mods, k_gate):
    parts = [mods[c][k_gate] * y[s:e] for s, e, c in runs]
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def transformer_block(h, w, runs, mods, cos, sin):
    """mods rows: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp; runs: (start, end, combo)."""
    n = _modulate(rms_norm_torch(h, w["norm1.weight"], EPS), runs, mods, 0, 1)
    h = h + _gate(attention(n, w, cos, sin), runs, mods, 2)
    n = _modulate(rms_norm_torch(h, w["norm2.weight"], EPS), runs, mods, 3, 4)
    return h + _gate(feed_forward(n, w), runs, mods, 5)
