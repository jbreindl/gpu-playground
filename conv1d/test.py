"""conv1d declarations, used by `just test conv1d` and the root notebook."""

from pathlib import Path

import torch
import torch.nn.functional as F

from common import explore
from common.harness import build

ext = build(
    Path(__file__).with_name("conv1d.cu"),
    cpp_decls="torch::Tensor conv1d(torch::Tensor x, torch::Tensor f);",
    functions=["conv1d"],
)

op = ext.conv1d

RADIUS = 2  # filter is 2 * RADIUS + 1 wide
K = 2 * RADIUS + 1


def ref(x, f):
    # torch's conv is cross-correlation (PMPP's formula); padding zero-fills the
    # ghost cells. float64 keeps cuDNN's TF32 out of the ground truth.
    y = F.conv1d(x.double()[None, None], f.double()[None, None], padding=f.shape[0] // 2)
    return y[0, 0].float()


baseline_label = "torch conv1d"


def baseline_inputs(x, f):
    return x[None, None], f[None, None]


def baseline(x, f):
    return F.conv1d(x, f, padding=f.shape[-1] // 2)


rtol = 1e-4
atol = 1e-4


def make_inputs(n):
    return torch.randn(n, device="cuda"), torch.randn(K, device="cuda")


def bytes_moved(n):
    return 2 * n * 4  # ideal: read x once, write y once (float32)


def flops(n):
    return 2 * n * K  # one multiply-add per filter tap per output


check_sizes = [1, 2, 3, 5, 255, 256, 257, 1023, 1024, 1025, 1 << 20, 10_000_019]
sweep_k = (10, 26)

if __name__ == "__main__":
    explore.main(globals())
