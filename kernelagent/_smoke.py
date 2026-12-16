"""Tiny kernels that prove each backend can compile and run on this GPU."""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_one(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1.0, mask=mask)


def triton_works() -> None:
    x = torch.zeros(1000, device="cuda")
    _add_one[(triton.cdiv(1000, 256),)](x, 1000, BLOCK=256)
    torch.cuda.synchronize()
    if not torch.all(x == 1):
        raise RuntimeError("the test kernel ran but gave wrong results")
