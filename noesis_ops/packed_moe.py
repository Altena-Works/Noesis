"""Zero-Degradation Packed 3D Sparse MoE (adapted from Miyamoto-Renya/Why).

Drop-in replacement for dense einsum over all experts in AuxFreeCoarseMoE:
  - Preserves 100% IDENTICAL checkpoint weight shapes: w12 [E, D, 2*F], w3 [E, F, D]
  - Computes ONLY selected top_k experts (2x fewer FLOPs & 2x lower MoE activation VRAM for E=4, K=2)
  - Fast Path A: Native SM80+ `torch._grouped_mm` (zero padding, zero Python loops)
  - Fast Path B: Vectorized `torch.bmm` across experts (exact fallback when grouped_mm unavailable)
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

_HAS_GROUPED_MM = (
    hasattr(torch, "_grouped_mm")
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability(0)[0] >= 8
)


try:
    _compiler_disable = torch.compiler.disable
except AttributeError:
    def _compiler_disable(fn):
        return fn


@_compiler_disable
def packed_coarse_moe_routed(
    x: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    use_grouped_mm: bool | None = None,
) -> torch.Tensor:
    """Compute routed sparse MoE output using packed expert dispatch (zero Python loops).

    Shapes:
      x:        [B, M, D]
      w12:      [E, D, 2*F]
      w3:       [E, F, D]
      topk_idx: [B, M, K] (int64)
      topk_w:   [B, M, K] (normalized routing weights)
    """
    B, M, D = x.shape
    E = w12.shape[0]
    K = topk_idx.shape[-1]
    N = B * M
    flat_x = x.reshape(N, D)
    flat_experts = topk_idx.reshape(-1)
    flat_weights = topk_w.reshape(-1)
    token_ids = torch.arange(N, device=x.device).repeat_interleave(K)

    order = torch.argsort(flat_experts)
    s_experts = flat_experts[order]
    s_tokens = token_ids[order]
    s_weights = flat_weights[order]

    compute_dtype = torch.bfloat16 if torch.is_autocast_enabled() else x.dtype
    s_x = flat_x[s_tokens].to(compute_dtype)

    try_gmm = _HAS_GROUPED_MM if use_grouped_mm is None else use_grouped_mm
    if try_gmm and x.is_cuda and compute_dtype in (torch.bfloat16, torch.float16):
        offs = torch.bincount(s_experts, minlength=E).cumsum(0, dtype=torch.int32)
        h12 = torch._grouped_mm(s_x, w12.to(compute_dtype), offs=offs)
        a, b = h12.chunk(2, dim=-1)
        s_y = torch._grouped_mm(F.silu(a) * b, w3.to(compute_dtype), offs=offs)
        s_y = s_y * s_weights.to(compute_dtype).unsqueeze(-1)
        out = torch.zeros((N, D), device=x.device, dtype=compute_dtype)
        out.index_add_(0, s_tokens, s_y)
        return out.to(x.dtype).view(B, M, D)

    # Vectorized batched bmm fallback (zero Python loops, works in FP32/BF16/CPU)
    counts = torch.bincount(s_experts, minlength=E)
    max_cap = int(counts.max().item())
    if max_cap == 0:
        return torch.zeros_like(x)
    starts = counts.cumsum(0) - counts
    within_pos = torch.arange(s_experts.numel(), device=x.device) - starts[s_experts]

    x_buf = torch.zeros((E, max_cap, D), device=x.device, dtype=compute_dtype)
    x_buf[s_experts, within_pos] = s_x
    h12 = torch.bmm(x_buf, w12.to(compute_dtype))
    a, b = h12.chunk(2, dim=-1)
    y_buf = torch.bmm(F.silu(a) * b, w3.to(compute_dtype))

    s_y = y_buf[s_experts, within_pos] * s_weights.to(compute_dtype).unsqueeze(-1)
    out = torch.zeros((N, D), device=x.device, dtype=compute_dtype)
    out.index_add_(0, s_tokens, s_y)
    return out.to(x.dtype).view(B, M, D)
