"""Hand-written Triton softmax: a starting point and a test of the harness.

Each program handles one row. Rows that fit in one block are done in a single pass;
longer rows use an online (running max / running sum) loop.
"""
import torch
import triton
import triton.language as tl

MAX_SINGLE_BLOCK = 8192


@triton.jit
def _softmax_one_pass(x_ptr, y_ptr, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride + cols, y, mask=mask)


@triton.jit
def _softmax_online(x_ptr, y_ptr, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * stride
    m = tl.full([BLOCK], -float("inf"), tl.float32)
    s = tl.zeros([BLOCK], tl.float32)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < N, other=-float("inf"))
        m_new = tl.maximum(m, x)
        s = s * tl.exp(m - m_new) + tl.exp(x - m_new)
        m = m_new
    row_max = tl.max(m, axis=0)
    total = tl.sum(s * tl.exp(m - row_max), axis=0)
    for start in range(0, N, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(base + cols, mask=mask, other=-float("inf"))
        tl.store(y_ptr + row * stride + cols, tl.exp(x - row_max) / total, mask=mask)


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(N)
    if block <= MAX_SINGLE_BLOCK:
        warps = 4 if block <= 2048 else 8
        _softmax_one_pass[(M,)](x, y, x.stride(0), N, BLOCK=block, num_warps=warps)
    else:
        _softmax_online[(M,)](x, y, x.stride(0), N, BLOCK=2048, num_warps=8)
    return y
