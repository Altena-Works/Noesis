"""Fused 1-Pass Register-Resident Triton GatedDiagSSM Scan (Forward + Backward).

Eliminates ALL log2(T) HBM torch.cat doubling scans in GatedDiagSSMBlock!
Recurrence: h_t = a_t * h_{t-1} + b_t  (strictly causal, FP32 register state).
"""
from __future__ import annotations
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _diag_ssm_fwd_kernel(
        A_ptr, B_ptr, H0_ptr, Y_ptr,
        T, D,
        HAS_H0: tl.constexpr,
        s_a_b, s_a_t, s_a_d,
        s_b_b, s_b_t, s_b_d,
        s_h0_b, s_h0_d,
        s_y_b, s_y_t, s_y_d,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        if HAS_H0:
            h = tl.load(H0_ptr + b * s_h0_b + offs_d * s_h0_d, mask=mask, other=0.0).to(tl.float32)
        else:
            h = tl.zeros((BLOCK_D,), dtype=tl.float32)

        for t in range(T):
            a_t = tl.load(A_ptr + b * s_a_b + t * s_a_t + offs_d * s_a_d, mask=mask, other=0.0).to(tl.float32)
            b_t = tl.load(B_ptr + b * s_b_b + t * s_b_t + offs_d * s_b_d, mask=mask, other=0.0).to(tl.float32)
            h = a_t * h + b_t
            tl.store(Y_ptr + b * s_y_b + t * s_y_t + offs_d * s_y_d, h, mask=mask)

    @triton.jit
    def _diag_ssm_bwd_kernel(
        A_ptr, Y_ptr, H0_ptr, dY_ptr,
        dA_ptr, dB_ptr, dH0_ptr,
        T, D,
        HAS_H0: tl.constexpr,
        s_a_b, s_a_t, s_a_d,
        s_y_b, s_y_t, s_y_d,
        s_h0_b, s_h0_d,
        s_dy_b, s_dy_t, s_dy_d,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs_d < D

        dh = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for ti in range(T):
            t = T - 1 - ti
            dy_t = tl.load(dY_ptr + b * s_dy_b + t * s_dy_t + offs_d * s_dy_d, mask=mask, other=0.0).to(tl.float32)
            a_t = tl.load(A_ptr + b * s_a_b + t * s_a_t + offs_d * s_a_d, mask=mask, other=0.0).to(tl.float32)
            dh = dh + dy_t
            if t > 0:
                h_prev = tl.load(Y_ptr + b * s_y_b + (t - 1) * s_y_t + offs_d * s_y_d, mask=mask, other=0.0).to(tl.float32)
            elif HAS_H0:
                h_prev = tl.load(H0_ptr + b * s_h0_b + offs_d * s_h0_d, mask=mask, other=0.0).to(tl.float32)
            else:
                h_prev = tl.zeros((BLOCK_D,), dtype=tl.float32)
            tl.store(dA_ptr + b * s_a_b + t * s_a_t + offs_d * s_a_d, dh * h_prev, mask=mask)
            tl.store(dB_ptr + b * s_a_b + t * s_a_t + offs_d * s_a_d, dh, mask=mask)
            dh = dh * a_t

        if HAS_H0:
            tl.store(dH0_ptr + b * s_h0_b + offs_d * s_h0_d, dh, mask=mask)


class _TritonDiagSSMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None):
        B, T, D = a.shape
        a_c = a.float().contiguous()
        b_c = b.float().contiguous()
        has_h0 = h0 is not None
        h0_c = h0.float().contiguous() if has_h0 else torch.empty(1, device=a.device, dtype=torch.float32)
        y = torch.empty((B, T, D), device=a.device, dtype=torch.float32)

        BLOCK_D = 128
        grid = (B, triton.cdiv(D, BLOCK_D))
        _diag_ssm_fwd_kernel[grid](
            a_c, b_c, h0_c, y, T, D, HAS_H0=has_h0,
            s_a_b=a_c.stride(0), s_a_t=a_c.stride(1), s_a_d=a_c.stride(2),
            s_b_b=b_c.stride(0), s_b_t=b_c.stride(1), s_b_d=b_c.stride(2),
            s_h0_b=h0_c.stride(0) if has_h0 else 0, s_h0_d=h0_c.stride(1) if has_h0 else 0,
            s_y_b=y.stride(0), s_y_t=y.stride(1), s_y_d=y.stride(2),
            BLOCK_D=BLOCK_D, num_warps=4,
        )
        ctx.save_for_backward(a_c, y, h0_c)
        ctx.has_h0 = has_h0
        ctx.in_dtypes = (a.dtype, b.dtype, h0.dtype if has_h0 else None)
        return y.to(b.dtype)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a_c, y, h0_c = ctx.saved_tensors
        B, T, D = a_c.shape
        dy_c = dy.float().contiguous()
        da = torch.empty_like(a_c)
        db = torch.empty_like(a_c)
        dh0 = torch.empty((B, D), device=a_c.device, dtype=torch.float32) if ctx.has_h0 else torch.empty(1, device=a_c.device, dtype=torch.float32)

        BLOCK_D = 128
        grid = (B, triton.cdiv(D, BLOCK_D))
        _diag_ssm_bwd_kernel[grid](
            a_c, y, h0_c, dy_c, da, db, dh0, T, D, HAS_H0=ctx.has_h0,
            s_a_b=a_c.stride(0), s_a_t=a_c.stride(1), s_a_d=a_c.stride(2),
            s_y_b=y.stride(0), s_y_t=y.stride(1), s_y_d=y.stride(2),
            s_h0_b=h0_c.stride(0) if ctx.has_h0 else 0, s_h0_d=h0_c.stride(1) if ctx.has_h0 else 0,
            s_dy_b=dy_c.stride(0), s_dy_t=dy_c.stride(1), s_dy_d=dy_c.stride(2),
            BLOCK_D=BLOCK_D, num_warps=4,
        )
        dt_a, dt_b, dt_h0 = ctx.in_dtypes
        return da.to(dt_a), db.to(dt_b), (dh0.to(dt_h0) if ctx.has_h0 else None)


try:
    _compiler_disable = torch.compiler.disable
except AttributeError:
    def _compiler_disable(fn):
        return fn


@_compiler_disable
def _apply_diag_ssm(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None):
    return _TritonDiagSSMFn.apply(a, b, h0)


def gated_diag_ssm_scan_triton(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None = None, return_final_state: bool = False):
    y = _apply_diag_ssm(a, b, h0)
    if return_final_state:
        return y, y[:, -1]
    return y
