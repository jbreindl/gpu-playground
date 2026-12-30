"""attention declarations, used by `just test attention` and the notebooks."""

import math

import torch
import torch.nn.functional as F

from attention.helion_attention import helion_attention
from common import explore
from common.harness import default_device

DEVICE = default_device()
B = 2
H = 8
D = 64
DTYPE = torch.float32 if DEVICE.type == "mps" else torch.float16
IS_CAUSAL = False


def _helion_3d(q, k, v):
    # Adapter for the 3D (B*H, n, D) Helion kernel.
    b, h, n, d = q.shape
    return helion_attention(
        q.reshape(b * h, n, d),
        k.reshape(b * h, n, d),
        v.reshape(b * h, n, d),
    ).reshape(b, h, n, d)


# Add each implementation here as you build it to check and plot them side by side, e.g.:
# from pathlib import Path
# from common.harness import build
# from attention.helion_flash import flash_attention as helion_flash
#
# cuda_flash = build(
#     Path(__file__).with_name("flash.cu"),
#     cpp_decls="torch::Tensor flash_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v);",
#     functions=["flash_attention"],
# ).flash_attention
ops = {
    "helion": _helion_3d,
}


def ref(q, k, v):
    # Exact float64 attention (avoids fp16/TF32 accumulation drift in the ground truth).
    # MPS does not support float64, so move to CPU before casting to double.
    if q.device.type == "mps":
        qf, kf, vf = q.cpu().double(), k.cpu().double(), v.cpu().double()
    else:
        qf, kf, vf = q.double(), k.double(), v.double()
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    if IS_CAUSAL:
        n_q, n_kv = q.shape[-2], k.shape[-2]
        mask = torch.ones((n_q, n_kv), device=qf.device, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf).to(dtype=q.dtype).to(device=q.device)


# Benchmark against native PyTorch SDPA rather than the float64 ref.
def baseline(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=IS_CAUSAL)


baseline_label = "torch SDPA (causal)" if IS_CAUSAL else "torch SDPA"

# Online softmax + fp16 matmuls differ slightly from float64 ground truth.
rtol = 1e-2
atol = 1e-2


def make_inputs(n):
    # n is sequence length; Q, K, V all have shape (B, H, n, D).
    return (
        torch.randn(B, H, n, D, device=DEVICE, dtype=DTYPE),
        torch.randn(B, H, n, D, device=DEVICE, dtype=DTYPE),
        torch.randn(B, H, n, D, device=DEVICE, dtype=DTYPE),
    )


def bytes_moved(n):
    # Ideal FlashAttention HBM traffic: read Q, K, V once and write O once.
    return 4 * B * H * n * D * DTYPE.itemsize


def flops(n):
    # QK^T (2 * B * H * n^2 * D) + PV (2 * B * H * n^2 * D); halved when causal.
    return (2 if IS_CAUSAL else 4) * B * H * n * n * D


# Sequence lengths hitting tile boundaries (non-multiples of 16, 32, 64, 128).
check_sizes = [1, 7, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513, 1024]
sweep_k = (6, 12)  # n = 64 .. 4096

if __name__ == "__main__":
    explore.main(globals())
