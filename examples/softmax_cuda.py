"""Hand-written CUDA C++ softmax, compiled at runtime with NVRTC via CuPy.

One block per row; each thread keeps a running max/sum (online softmax), then the
block combines them with warp shuffles and a small shared-memory reduction.
"""
import cupy as cp
import numpy as np
import torch

_SRC = r"""
#define NEG_INF __int_as_float(0xff800000)
__device__ __forceinline__ void combine(float& m, float& s, float m2, float s2) {
    float mn = fmaxf(m, m2);
    if (mn == NEG_INF) { s = 0.f; m = mn; return; }
    s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
    m = mn;
}

extern "C" __global__ void softmax_rows(const float* __restrict__ x, float* __restrict__ y, int N) {
    const float* xr = x + (size_t)blockIdx.x * N;
    float* yr = y + (size_t)blockIdx.x * N;
    float m = NEG_INF, s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) combine(m, s, xr[i], 1.f);

    for (int off = 16; off > 0; off >>= 1)
        combine(m, s, __shfl_xor_sync(0xffffffff, m, off), __shfl_xor_sync(0xffffffff, s, off));

    __shared__ float sm[32], ss[32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { sm[warp] = m; ss[warp] = s; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x / 32;
        m = lane < nw ? sm[lane] : NEG_INF;
        s = lane < nw ? ss[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1)
            combine(m, s, __shfl_xor_sync(0xffffffff, m, off), __shfl_xor_sync(0xffffffff, s, off));
        if (lane == 0) { sm[0] = m; ss[0] = s; }
    }
    __syncthreads();
    float row_max = sm[0], inv = 1.f / ss[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = __expf(xr[i] - row_max) * inv;
}
"""

_kernel = cp.RawModule(code=_SRC, options=("--std=c++17",)).get_function("softmax_rows")


def kernel_fn(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    M, N = x.shape
    y = torch.empty_like(x)
    threads = 1024 if N >= 4096 else 256 if N >= 512 else 32
    _kernel((M,), (threads,), (cp.asarray(x), cp.asarray(y), np.int32(N)))
    return y
