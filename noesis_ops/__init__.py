"""noesis_ops — Native PyTorch Operator Extension for the Noesis Architecture.

Provides F.scaled_dot_product_attention-style drop-in primitives for Noesis v3.1
(Zero-KV, Attention-Free, strict O(1) GPU state):
  - noesis_ops.gated_delta_rule(...)
  - noesis_ops.chunked_ce_zloss(...)
  - noesis_ops.double_householder_so8_scan(...)
  - noesis_ops.gated_diag_ssm_scan(...)

Zero-degradation guarantee: all accelerated backends (Triton on Linux A100, CUDA C++ on Windows RTX 4080)
are verified against the exact Pure-PyTorch reference oracle (FP32 max_abs_err < 1e-4, causal_leak == 0.0).
"""
from __future__ import annotations

from .reference import (
    gated_delta_rule_ref,
    sequential_gated_delta_rule_ref,
    double_householder_so8_scan_ref,
    gated_diag_ssm_scan_ref,
    chunked_ce_zloss_ref,
)
from .chunked_ce import chunked_ce_zloss
from .packed_moe import packed_coarse_moe_routed

try:
    from .triton_delta import (
        gated_delta_rule_triton,
        gated_delta_rule_prepare_state,
        gated_delta_rule_readout,
        HAS_TRITON,
    )
except Exception:
    gated_delta_rule_triton = None
    gated_delta_rule_prepare_state = None
    gated_delta_rule_readout = None
    HAS_TRITON = False

try:
    from .triton_so8 import double_householder_so8_scan_triton
except Exception:
    double_householder_so8_scan_triton = None

try:
    from .triton_ssm import gated_diag_ssm_scan_triton
except Exception:
    gated_diag_ssm_scan_triton = None

try:
    from . import _noesis_cuda_ext
    HAS_CUDA_EXT = True
except Exception:
    _noesis_cuda_ext = None
    HAS_CUDA_EXT = False


def gated_delta_rule(
    q, k, v, alpha, beta,
    h0=None,
    chunk_size: int = 32,
    return_final_state: bool = False,
    backend: str = "auto",
):
    """Drop-in Fused WY-GatedDeltaRule (supports beta in (0, 2) Householder reflection).

    Shapes:
      q, k: [B, H, T, dk] (L2-normalized)
      v:    [B, H, T, dv]
      alpha, beta: [B, H, T]
      h0:   optional [B, H, dv, dk] initial O(1) state
    """
    if backend == "pytorch":
        return gated_delta_rule_ref(q, k, v, alpha, beta, h0=h0, chunk_size=chunk_size, return_final_state=return_final_state)
    if backend in ("auto", "triton") and HAS_TRITON and q.is_cuda and q.shape[-1] in (32, 64, 128) and chunk_size == 32:
        return gated_delta_rule_triton(q, k, v, alpha, beta, h0=h0, return_final_state=return_final_state)
    return gated_delta_rule_ref(q, k, v, alpha, beta, h0=h0, chunk_size=chunk_size, return_final_state=return_final_state)


def double_householder_so8_scan(u1, u2, h0, s0=None, return_final_state: bool = False, backend: str = "auto"):
    if backend in ("auto", "triton") and HAS_TRITON and double_householder_so8_scan_triton is not None and u1.is_cuda and s0 is None:
        return double_householder_so8_scan_triton(u1, u2, h0, return_final_state=return_final_state)
    return double_householder_so8_scan_ref(u1, u2, h0, s0=s0, return_final_state=return_final_state)


def gated_diag_ssm_scan(a, b, h0=None, return_final_state: bool = False, backend: str = "auto"):
    if backend in ("auto", "triton") and HAS_TRITON and gated_diag_ssm_scan_triton is not None and a.is_cuda:
        return gated_diag_ssm_scan_triton(a, b, h0=h0, return_final_state=return_final_state)
    return gated_diag_ssm_scan_ref(a, b, h0=h0, return_final_state=return_final_state)


__all__ = [
    "gated_delta_rule",
    "gated_delta_rule_prepare_state",
    "gated_delta_rule_readout",
    "chunked_ce_zloss",
    "packed_coarse_moe_routed",
    "double_householder_so8_scan",
    "gated_diag_ssm_scan",
    "gated_delta_rule_ref",
    "sequential_gated_delta_rule_ref",
    "chunked_ce_zloss_ref",
    "HAS_TRITON",
    "HAS_CUDA_EXT",
]
