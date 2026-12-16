"""Row-wise softmax over the last dimension of a 2D fp32 tensor."""
import torch


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


def make_inputs(M: int, N: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(M, N, generator=g, device="cuda", dtype=torch.float32) * 3,)


TEST_SHAPES = [
    dict(M=1, N=1),
    dict(M=3, N=17),
    dict(M=129, N=1000),
    dict(M=64, N=4096),
    dict(M=8, N=20000),  # long rows that may not fit in one block
]
BENCH_SHAPES = [dict(M=4096, N=1024), dict(M=1024, N=8192)]
ATOL, RTOL = 1e-6, 1e-4


def bytes_moved(M: int, N: int) -> int:
    return 2 * M * N * 4  # read x once, write y once
