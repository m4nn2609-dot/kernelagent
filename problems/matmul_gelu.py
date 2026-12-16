"""fp16 matmul with fused bias + GELU (tanh approximation): gelu(a @ b + bias)."""
import torch
import torch.nn.functional as F


def reference(a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.gelu((a.float() @ b.float()) + bias.float(), approximate="tanh").to(a.dtype)


def make_inputs(M: int, N: int, K: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(M, K, generator=g, device="cuda", dtype=torch.float16) / K ** 0.5
    b = torch.randn(K, N, generator=g, device="cuda", dtype=torch.float16)
    bias = torch.randn(N, generator=g, device="cuda", dtype=torch.float16)
    return a, b, bias


TEST_SHAPES = [dict(M=1, N=1, K=1), dict(M=33, N=65, K=17), dict(M=128, N=256, K=512), dict(M=500, N=300, K=1000)]
BENCH_SHAPES = [dict(M=2048, N=2048, K=2048), dict(M=4096, N=1024, K=4096)]
ATOL, RTOL = 2e-2, 2e-2


def flops(M: int, N: int, K: int) -> int:
    return 2 * M * N * K
