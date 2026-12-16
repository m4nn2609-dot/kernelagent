"""Fused residual add + RMSNorm in fp16, as used in LLM transformer blocks.

Returns both the normalized output and the updated residual (x + residual).
"""
import torch


def reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor):
    h = x + residual
    hf = h.float()
    y = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (y * weight.float()).to(x.dtype), h


def make_inputs(M: int, N: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(M, N, generator=g, device="cuda", dtype=torch.float16)
    r = torch.randn(M, N, generator=g, device="cuda", dtype=torch.float16)
    w = torch.rand(N, generator=g, device="cuda", dtype=torch.float16) + 0.5
    return x, r, w


TEST_SHAPES = [dict(M=1, N=8), dict(M=5, N=1000), dict(M=77, N=4096), dict(M=16, N=12288)]
BENCH_SHAPES = [dict(M=8192, N=4096), dict(M=2048, N=8192)]
ATOL, RTOL = 1e-2, 1e-2


def bytes_moved(M: int, N: int) -> int:
    return 4 * M * N * 2 + N * 2  # read x, residual; write y, h; read weight
