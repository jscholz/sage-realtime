"""Custom GPU kernels for 8-bit weights (written in Triton).

Why: at full precision one decoded token reads ~15 GiB of weights; the
arithmetic is cheap, the memory traffic is the cost. Stored as 8-bit integers
the same matrices are half the size — but PyTorch has no fast "8-bit matrix
times half-precision vector" on the GPU, and converting the matrix back to
floats before every multiply would read and write more memory than it saves.
These kernels do the conversion and the multiply in one pass ("fused"): each
GPU thread block reads a tile of 8-bit weights, widens it in registers, and
multiplies it with the activations straight away. Nothing wider than the
8-bit matrix ever touches memory.

    y[l, m] = scale[m] * sum_k  W8[m, k] * x[l, k]

Two kernels, because the two cases stress different things:
  qgemv   one input row (decoding one token): pure memory-bound streaming
  qgemm   several input rows (a second of audio, a prompt): uses the GPU's
          matrix-multiply hardware on 16-wide tiles
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qgemv_kernel(w_ptr, x_ptr, scale_ptr, y_ptr, M, K, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    row_ok = rows < M
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        col_ok = cols < K
        w = tl.load(w_ptr + rows[:, None] * K + cols[None, :], mask=row_ok[:, None] & col_ok[None, :], other=0)
        x = tl.load(x_ptr + cols, mask=col_ok, other=0.0)
        acc += tl.sum(w.to(tl.float32) * x.to(tl.float32)[None, :], axis=1)
    scale = tl.load(scale_ptr + rows, mask=row_ok, other=0.0)
    tl.store(y_ptr + rows, (acc * scale).to(y_ptr.dtype.element_ty), mask=row_ok)


@triton.jit
def _qgemm_kernel(w_ptr, x_ptr, scale_ptr, y_ptr, M, K, L, BM: tl.constexpr, BK: tl.constexpr, BL: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_l = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    ls = pid_l * BL + tl.arange(0, BL)
    row_ok = rows < M
    l_ok = ls < L
    acc = tl.zeros((BM, BL), dtype=tl.float32)
    for k0 in range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        col_ok = cols < K
        w = tl.load(w_ptr + rows[:, None] * K + cols[None, :], mask=row_ok[:, None] & col_ok[None, :], other=0)
        x = tl.load(x_ptr + ls[None, :] * K + cols[:, None], mask=l_ok[None, :] & col_ok[:, None], other=0.0)   # [BK, BL]
        acc = tl.dot(w.to(tl.float16), x.to(tl.float16), acc)
    scale = tl.load(scale_ptr + rows, mask=row_ok, other=0.0)
    out = (acc * scale[:, None]).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + ls[None, :] * M + rows[:, None], out, mask=row_ok[:, None] & l_ok[None, :])


def qlinear(x: torch.Tensor, w8: torch.Tensor, scale: torch.Tensor, *, bm_v: int = 16, bk_v: int = 256, bm_m: int = 64, bk_m: int = 64) -> torch.Tensor:
    """x [..., K] (bf16/fp16/fp32) times W8 [M, K] (int8, one scale per row) -> [..., M] in x's type."""
    M, K = w8.shape
    lead = x.shape[:-1]
    x2 = x.reshape(-1, K).contiguous()
    L = x2.shape[0]
    y = torch.empty((L, M), device=x.device, dtype=x.dtype)
    if L == 1:
        _qgemv_kernel[(triton.cdiv(M, bm_v),)](w8, x2, scale, y, M, K, BM=bm_v, BK=bk_v)
    else:
        BL = 16
        _qgemm_kernel[(triton.cdiv(M, bm_m), triton.cdiv(L, BL))](w8, x2, scale, y, M, K, L, BM=bm_m, BK=bk_m, BL=BL)
    return y.reshape(*lead, M)


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-precision [M, K] -> (int8 [M, K], float32 scale [M]); symmetric, one scale per output row."""
    x = w.float()
    scale = x.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    q = torch.round(x / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()
