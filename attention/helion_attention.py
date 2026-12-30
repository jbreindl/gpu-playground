import math
import os

import helion
import torch
from helion import language as hl

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)
_DEFAULT_BACKEND = "metal" if DEVICE.type == "mps" else "triton"
BACKEND = os.environ.get("HELION_BACKEND", _DEFAULT_BACKEND)
AUTOTUNE_EFFORT = os.environ.get("HELION_AUTOTUNE_EFFORT", "none")


@helion.kernel(
    backend=BACKEND,
    static_shapes=False,
    autotune_effort=AUTOTUNE_EFFORT,
)
def helion_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    batch, seq_len, d = q.shape
    out = torch.empty_like(q)
    d = hl.specialize(d)
    sqrt_d = math.sqrt(d)

    for tile_batch, tile_q in hl.tile([batch, seq_len]):
        max_val = hl.full([tile_batch, tile_q], float("-inf"), q.dtype)
        sum_exp = hl.zeros([tile_batch, tile_q], q.dtype)
        o = hl.zeros([tile_batch, tile_q, d], q.dtype)

        q_tile = q[tile_batch, tile_q]

        for tile_kv in hl.tile(seq_len):
            k_tile = k[tile_batch, tile_kv, :]
            v_tile = v[tile_batch, tile_kv, :]

            scores = (q_tile @ k_tile.transpose(1, 2)) / sqrt_d

            # compute and update max
            max_i = torch.amax(scores, dim=-1)
            new_max = torch.maximum(max_val, max_i)

            # scale
            scale_factor = torch.exp(max_val - new_max)
            sum_exp = sum_exp * scale_factor
            o = o * scale_factor[..., None]

            # update
            exp_scores = torch.exp(scores - new_max[..., None])
            sum_exp = sum_exp + torch.sum(exp_scores, dim=-1)
            o = o + exp_scores @ v_tile

            max_val = new_max

        out[tile_batch, tile_q] = o / sum_exp[..., None]
    return out


if __name__ == "__main__":
    import torch.nn.functional as F

    input_shape = 128, 128, 128
    q = torch.randn(input_shape, device=DEVICE)
    k = torch.randn(input_shape, device=DEVICE)
    v = torch.randn(input_shape, device=DEVICE)

    out = helion_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)

    max_err = (out - ref).abs().max().item()
    print(f"max abs err: {max_err:.6g}")
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    print("PASS")
