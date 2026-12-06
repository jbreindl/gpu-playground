"""softmax_reduce declarations, used by `just test softmax_reduce`, notebook.py, and colab.ipynb."""

from pathlib import Path

import torch
import torch.nn.functional as F

from common import explore
from common.harness import build

BLOCK_SIZE = 512

ext = build(
    Path(__file__).with_name("softmax_reduce.cu"),
    cpp_decls="torch::Tensor softmax_reduce(torch::Tensor input, int64_t block_size);",
    functions=["softmax_reduce"],
)


def op(x: torch.Tensor) -> torch.Tensor:
    return ext.softmax_reduce(x, BLOCK_SIZE)


def ref(x: torch.Tensor) -> torch.Tensor:
    """Per-block (max, sum(exp(x - max))) stacked as shape (2, num_blocks)."""
    n = x.numel()
    rem = n % BLOCK_SIZE
    if rem:
        x = F.pad(x, (0, BLOCK_SIZE - rem), value=float("-inf"))
    chunks = x.reshape(-1, BLOCK_SIZE)
    block_max = chunks.max(dim=1).values
    block_sum = torch.exp(chunks - block_max.unsqueeze(1)).sum(dim=1)
    return torch.stack((block_max, block_sum), dim=0)


def make_inputs(n: int):
    return (torch.randn(n, device="cuda"),)


def bytes_moved(n: int) -> int:
    blocks = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    return (n + 2 * blocks) * 4  # read input, write per-block max and sum (float32)


flops = None

# __expf is fast-math single-precision exp; allow a small margin over strict float32 tol.
rtol = 1e-5
atol = 1e-5

check_sizes = [1, 31, 32, 33, 256, 511, 512, 513, 1024, 1 << 20, 10_000_019]
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
