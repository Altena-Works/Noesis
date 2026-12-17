"""Noesis v1 — Strictly Attention-Free, Tokenizer-Free UTF-8 Byte-Level Architecture with O(1) Memory.

Core Invariants:
  - Strictly Attention-Free (no attention layers, 0 B GPU KV-Cache, 0 RoPE)
  - Constant O(1) GPU recurrent state across arbitrary context lengths
  - Tokenizer-Free UTF-8 Byte-Level (vocab=256) with Unit-Octonion S^7 Causal Bigram Embedding
  - 13L Hourglass Topology (1 Fine Enc + 9 Coarse Core @ C=4 + 3 Fine Dec)
  - Ho-Kalman Dual-Read Gated DeltaRule + Orthogonal H_64 WHT + Double-Householder SO(8) + Gated Diag-SSM
  - Zero-Lag Causal Chord + Fine-Conditional FiLM Bridge + Aux-Loss-Free Coarse-MoE
  - End-to-End Weight-Integrated Tier-3 Latent Memory Index (MLI, B_s=32, BOS-Safe Causal EMA Surprise Gate)
"""
from __future__ import annotations
import math
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import noesis_ops


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


def _hadamard_matrix(n: int) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H_n (H_n @ H_n = I, 0 learnable params)."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


class GatedDiagSSMBlock(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d)
        self.in_proj = nn.Linear(d, 3 * d, bias=False)
        self.dw_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.decay_bias = nn.Parameter(torch.full((d,), 2.2))
        self.out_proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u, g, ra = self.in_proj(self.norm1(x)).chunk(3, dim=-1)
        uc = F.silu(self.dw_conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        a = torch.sigmoid(ra.float() + self.decay_bias.float()).clamp(1e-4, 0.9995)
        y = noesis_ops.gated_diag_ssm_scan(a, (1.0 - a) * uc.float()).to(x.dtype)
        x = x + self.out_proj(y * F.silu(g))
        return x + self.ffn(self.norm2(x))


class DoubleHouseholderSO8BlockV2(nn.Module):
    """Bit-exact ro_in(-hf) = -ro_in(hf) linearity fusion (4.000 d^2, saves 1.0 d^2 vs v1)."""
    def __init__(self, d: int, ffn: nn.Module):
        super().__init__()
        self.G = d // 8
        self.in_norm = RMSNorm(d)
        self.to_u = nn.Linear(d, self.G * 16, bias=False)
        self.h0 = nn.Parameter(torch.zeros(self.G, 8))
        with torch.no_grad():
            self.h0[:, 0] = 1.0
        self.ro_in = nn.Linear(d, d, bias=False)
        self.ro_out = nn.Linear(d, d, bias=False)
        self.out_norm = RMSNorm(d)
        self.gamma = nn.Parameter(torch.tensor(0.25))
        self.norm2 = RMSNorm(d)
        self.ffn = ffn

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        B, M, D = u.shape
        uv = self.to_u(self.in_norm(u)).view(B, M, self.G, 2, 8)
        h = noesis_ops.double_householder_so8_scan(uv[..., 0, :], uv[..., 1, :], self.h0)
        hf = h.reshape(B, M, D).to(u.dtype)
        # Carbon bit-exact linearity fusion: ro_in(-hf) == -ro_in(hf)
        r = self.ro_in(hf)
        z = 0.5 * (F.gelu(r) + F.gelu(-r))
        u = u + self.out_norm(torch.tanh(self.gamma) * self.ro_out(z))
        return u + self.ffn(self.norm2(u))


class AuxFreeCoarseMoEV2(nn.Module):
    """Fine-Grained Aux-Loss-Free MoE: 1 Shared (1056) + 28 Routed Top-2 (1056) -> Active 1.125d."""
    def __init__(self, d: int, d_ff_shared: int, d_ff_exp: int, n_experts: int = 28, top_k: int = 2):
        super().__init__()
        self.d, self.n_experts, self.top_k = d, n_experts, top_k
        self.shared = SwiGLU(d, d_ff_shared)
        self.router = nn.Linear(d, n_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(n_experts))
        self.w12 = nn.Parameter(torch.empty(n_experts, d, 2 * d_ff_exp))
        self.w3 = nn.Parameter(torch.empty(n_experts, d_ff_exp, d))
        nn.init.normal_(self.w12, std=0.02)
        nn.init.normal_(self.w3, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        scores = F.softmax(logits.float(), dim=-1)
        _, topk_idx = torch.topk(scores + self.router_bias, k=self.top_k, dim=-1)
        mask = F.one_hot(topk_idx, self.n_experts).sum(dim=-2).float()
        weights = scores * mask
        weights = (weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        if self.training:
            with torch.no_grad():
                load = mask.mean(dim=(0, 1))
                target = float(self.top_k) / self.n_experts
                self.router_bias.add_(1e-3 * torch.sign(target - load))

        if self.n_experts >= 8:
            topk_w = weights.gather(-1, topk_idx)
            routed = noesis_ops.packed_coarse_moe_routed(x, self.w12, self.w3, topk_idx, topk_w)
            return self.shared(x) + routed

        h12 = torch.einsum("bmd,edk->bmek", x, self.w12)
        a, b = h12.chunk(2, dim=-1)
        out_all = torch.einsum("bmek,ekd->bmed", F.silu(a) * b, self.w3)
        routed = (out_all * weights.unsqueeze(-1)).sum(dim=2)
        return self.shared(x) + routed


def _octonion_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Fano-plane Cayley-Dickson octonion multiplication on [..., 8] tensors."""
    a0, a1, a2, a3, a4, a5, a6, a7 = a.unbind(dim=-1)
    b0, b1, b2, b3, b4, b5, b6, b7 = b.unbind(dim=-1)
    return torch.stack([
        a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7,
        a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6,
        a0*b2 - a1*b3 + a2*b0 + a3*b1 + a4*b6 + a5*b7 - a6*b4 - a7*b5,
        a0*b3 + a1*b2 - a2*b1 + a3*b0 + a4*b7 - a5*b6 + a6*b5 - a7*b4,
        a0*b4 - a1*b5 - a2*b6 - a3*b7 + a4*b0 + a5*b1 + a6*b2 + a7*b3,
        a0*b5 + a1*b4 - a2*b7 + a3*b6 - a4*b1 + a5*b0 - a6*b3 + a7*b2,
        a0*b6 + a1*b7 + a2*b4 - a3*b5 - a4*b2 + a5*b3 + a6*b0 - a7*b1,
        a0*b7 - a1*b6 + a2*b5 + a3*b4 - a4*b3 - a5*b2 + a6*b1 + a7*b0,
    ], dim=-1)


def _octonion_byte_embed(e_raw: torch.Tensor) -> torch.Tensor:
    """Unit-Octonion (S^7 subset O) causal bigram byte encoding (strict causal_leak == 0.0)."""
    B, T, D = e_raw.shape
    a = F.normalize(e_raw.float().view(B, T, D // 8, 8), dim=-1)
    if T <= 1:
        return a.view(B, T, D).to(e_raw.dtype)
    prod = _octonion_mul(a[:, 1:], a[:, :-1])
    out = torch.cat([a[:, :1], 0.5 * (a[:, 1:] + prod)], dim=1)
    return out.view(B, T, D).to(e_raw.dtype)


def _causal_ema(x: torch.Tensor, lam: float = 0.75) -> torch.Tensor:
    """Exact BOS-safe causal EMA: ema[:, 0] = x[:, 0], ema[:, t] = lam*ema[:, t-1] + (1-lam)*x[:, t].
    Strict causal_leak == 0.0 bit-for-bit (exact lower-triangular Toeplitz / chunked scan)."""
    B, T, D = x.shape
    if T <= 1:
        return x
    # Exact causal scan in chunks of 32 (O(T) memory, 0 cuDNN Winograd bleed -> bit-exact 0.0 leak!)
    x_f = x.float()
    out = torch.empty_like(x_f)
    state = x_f[:, 0]
    out[:, 0] = state
    one_m = 1.0 - lam
    # Precompute 32x32 exact lower-triangular EMA weight matrix once per call
    C = 32
    idx = torch.arange(C, device=x.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [C, C]
    tril = (diff >= 0).float()
    W = (one_m * (lam ** diff.clamp(min=0).float())) * tril  # [C, C]
    pow_lam = (lam ** (idx + 1).float()).view(1, C, 1)       # [1, C, 1]
    t = 1
    while t < T:
        te = min(T, t + C)
        clen = te - t
        blk = x_f[:, t:te, :]  # [B, clen, D]
        y_blk = torch.matmul(W[:clen, :clen], blk) + pow_lam[:, :clen, :] * state.unsqueeze(1)
        out[:, t:te, :] = y_blk
        state = y_blk[:, -1, :]
        t = te
    return out.to(x.dtype)


class GatedDeltaRuleV2Block(nn.Module):
    """Noesis v1 Axis W (Complete):
    - Ho-Kalman Multi-Scale Head Split (H_fast + H_slow) + BOS-Safe Causal EMA Surprise Gate
    - Low-rank out_gate (d -> d/4 -> d, 0.5 d^2)
    - Optional In-State Dual-Read (2-Hop via cross-head low-rank q2, r=d/4, 0 B extra state)
    - Orthogonal Walsh-Hadamard H_dh incoherence (0 params, self-inverse)
    - Optional zero-detachable Tier-3 Latent MLI residual on H_slow (post-o1_norm, dec0)
    """
    def __init__(
        self,
        d: int,
        n_heads: int,
        ffn: nn.Module,
        dual_read: bool = True,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.d, self.H, self.dh, self.chunk_size = d, n_heads, d // n_heads, chunk_size
        self.h_slow = max(1, n_heads // 3)  # 4 for H=12, 14 for H=44
        self.h_fast = n_heads - self.h_slow
        self.dual_read = dual_read
        r_gate = max(64, d // 4)

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.k_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.v_conv = nn.Conv1d(d, d, kernel_size=4, padding=3, groups=d, bias=True)
        self.ab_proj = nn.Linear(d, 2 * n_heads, bias=True)
        with torch.no_grad():
            # Ho-Kalman Multi-Scale Init: H_fast tau in [2, 128], H_slow tau in [512, 16384]
            taus_fast = torch.logspace(math.log10(2.0), math.log10(128.0), self.h_fast) if self.h_fast > 0 else torch.empty(0)
            taus_slow = torch.logspace(math.log10(512.0), math.log10(16384.0), self.h_slow)
            taus = torch.cat([taus_fast, taus_slow])
            a_init = torch.exp(-1.0 / taus).clamp(1e-4, 1.0 - 1e-5)
            self.ab_proj.bias[:n_heads].copy_(torch.log(a_init / (1.0 - a_init)))
            self.ab_proj.bias[n_heads : n_heads + self.h_fast].fill_(0.0)       # logit(0.5)
            self.ab_proj.bias[n_heads + self.h_fast :].fill_(math.log(0.075 / 0.925))

        # BOS-Safe Causal EMA Surprise Gate on H_slow
        self.sal_proj = nn.Linear(d, self.h_slow, bias=False)
        nn.init.normal_(self.sal_proj.weight, std=0.02)
        self.sal_theta = nn.Parameter(torch.full((self.h_slow,), 0.5))
        self.sal_kappa = nn.Parameter(torch.full((self.h_slow,), 4.0))

        # Low-rank output gate (0.5 d^2 instead of 1.0 d^2)
        self.out_gate_down = nn.Linear(d, r_gate, bias=False)
        self.out_gate_up = nn.Linear(r_gate, d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

        # In-State Dual-Read (2-Hop) + 3-Way Multiplicative Readout
        if dual_read:
            self.o1_norm = RMSNorm(d)
            self.q2_down = nn.Linear(d, r_gate, bias=False)
            self.q2_up = nn.Linear(r_gate, d, bias=False)
            self.alpha_q2 = nn.Parameter(torch.zeros(d))
            self.gamma_hop2 = nn.Parameter(torch.full((d,), 0.25))
            self.gamma_tri = nn.Parameter(torch.zeros(d))
            self.o2_norm = RMSNorm(d)

        # Orthogonal Walsh-Hadamard H_dh (when dh is power of 2)
        self.use_wht = (self.dh & (self.dh - 1)) == 0
        if self.use_wht:
            self.register_buffer("H_wht", _hadamard_matrix(self.dh), persistent=False)

        self.norm2 = RMSNorm(d)
        self.ffn = ffn
        self.last_g_sal: torch.Tensor | None = None

    def _wht(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_wht:
            return x
        return torch.matmul(x, self.H_wht.to(x.dtype))

    def forward(
        self,
        x: torch.Tensor,
        mli_fn=None,
        evo_out=None,
        evo_ffn=None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = F.silu(self.q_conv(q.transpose(1, 2))[..., :T].transpose(1, 2))
        k = F.silu(self.k_conv(k.transpose(1, 2))[..., :T].transpose(1, 2))
        v = F.silu(self.v_conv(v.transpose(1, 2))[..., :T].transpose(1, 2))

        q1 = F.normalize(q.view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
        k1 = F.normalize(k.view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
        v1 = v.view(B, T, self.H, self.dh).transpose(1, 2)

        q1_w = self._wht(q1)
        k1_w = self._wht(k1)
        v1_w = self._wht(v1)

        # BOS-Safe Causal EMA Surprise Gate on H_slow (zero S_{t-1} dependence -> 100% parallel WY)
        ema = _causal_ema(x, lam=0.75)
        ema_prev = torch.cat([x[:, :1], ema[:, :-1]], dim=1)
        r_t = torch.log1p(
            (x.float() - ema_prev.float()).norm(dim=-1, keepdim=True)
            / (x.float().norm(dim=-1, keepdim=True) + 1e-6)
        )  # [B, T, 1], r_t[:, 0] == 0.0
        g_sal = torch.sigmoid(
            self.sal_kappa.view(1, 1, -1).float() * (r_t - self.sal_theta.view(1, 1, -1).float())
            + self.sal_proj(h).float()
        )  # [B, T, h_slow]
        self.last_g_sal = g_sal

        ab = self.ab_proj(h).view(B, T, 2, self.H)
        alpha = torch.sigmoid(ab[:, :, 0].transpose(1, 2).float())
        beta = 2.0 * torch.sigmoid(ab[:, :, 1].transpose(1, 2).float())
        beta_slow = beta[:, self.h_fast :, :] * g_sal.transpose(1, 2)
        beta = torch.cat([beta[:, : self.h_fast, :], beta_slow], dim=1)

        if self.dual_read and x.is_cuda and hasattr(noesis_ops, "gated_delta_rule_prepare_state"):
            state_ctx, _ = noesis_ops.gated_delta_rule_prepare_state(
                k1_w, v1_w, alpha, beta, chunk_size=self.chunk_size
            )
            y1_w = noesis_ops.gated_delta_rule_readout(q1_w, state_ctx)
            y1 = self._wht(y1_w).transpose(1, 2).contiguous().view(B, T, D)
            o1_n = self.o1_norm(y1)
            dq2 = self.alpha_q2.view(1, 1, -1) * self.q2_up(F.silu(self.q2_down(o1_n)))
            q2 = F.normalize((q + dq2).view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
            q2_w = self._wht(q2)
            y2_w = noesis_ops.gated_delta_rule_readout(q2_w, state_ctx)
            y2 = self._wht(y2_w).transpose(1, 2).contiguous().view(B, T, D)
            o2_n = self.o2_norm(y2)
            y = (
                y1
                + torch.tanh(self.gamma_hop2).view(1, 1, -1) * y2
                + torch.tanh(self.gamma_tri).view(1, 1, -1) * (o1_n * o2_n)
            )
        else:
            y1_w = noesis_ops.gated_delta_rule(q1_w, k1_w, v1_w, alpha, beta, chunk_size=self.chunk_size)
            y1 = self._wht(y1_w).transpose(1, 2).contiguous().view(B, T, D)
            if self.dual_read:
                o1_n = self.o1_norm(y1)
                dq2 = self.alpha_q2.view(1, 1, -1) * self.q2_up(F.silu(self.q2_down(o1_n)))
                q2 = F.normalize((q + dq2).view(B, T, self.H, self.dh).transpose(1, 2).float(), dim=-1)
                q2_w = self._wht(q2)
                y2_w = noesis_ops.gated_delta_rule(q2_w, k1_w, v1_w, alpha, beta, chunk_size=self.chunk_size)
                y2 = self._wht(y2_w).transpose(1, 2).contiguous().view(B, T, D)
                o2_n = self.o2_norm(y2)
                y = (
                    y1
                    + torch.tanh(self.gamma_hop2).view(1, 1, -1) * y2
                    + torch.tanh(self.gamma_tri).view(1, 1, -1) * (o1_n * o2_n)
                )
            else:
                y = y1

        # Post-o1_norm Tier-3 Latent MLI residual on H_slow (d_fast..D), 0.0 when detached
        if mli_fn is not None:
            y_mli = mli_fn(q1_w[:, self.h_fast :, :, :], self._wht)  # [B, T, h_slow*dh]
            if y_mli is not None:
                d_fast = self.h_fast * self.dh
                y = torch.cat([y[:, :, :d_fast], y[:, :, d_fast:] + y_mli.to(y.dtype)], dim=-1)

        gate = F.silu(self.out_gate_up(F.silu(self.out_gate_down(h))))
        yg = y * gate
        dx_out = self.out_proj(yg)
        if evo_out is not None:
            dx_out = dx_out + evo_out(yg)
        x = x + dx_out
        h2 = self.norm2(x)
        dx_ffn = self.ffn(h2)
        if evo_ffn is not None:
            dx_ffn = dx_ffn + evo_ffn(h2)
        return x + dx_ffn


class Tier3LatentMLI(nn.Module):
    """Zero-Growth Fixed-Capacity Latent MLI Bridge (Noesis v1 Official Spec).
    - SafeTensors keys: mli.{key_proj, q_proj, write_k, write_v, tau_proj, tau_0,
      kappa_ret, tau_sm, lambda_rec, lambda_supp, gamma_mli}
    - Training: intra-sequence causal segments (B_s=32, N_slots<=128, seg(s) < floor(t/B_s))
    - Inference: GPU-resident fixed K_max=8192 rank-1 WHT64 bank (0 B growth, detach == 0.0)
    """
    def __init__(self, d: int, h_slow: int, dh: int, seg_len: int = 32, top_k_peaks: int = 4, top_m: int = 4, is_byte_level: bool = False):
        super().__init__()
        self.d, self.h_slow, self.dh = d, h_slow, dh
        self.is_byte_level = is_byte_level
        self.d_k = 128 if d <= 1024 else 256
        self.d_m = h_slow * dh
        self.seg_len = seg_len
        self.top_k_peaks = top_k_peaks
        self.top_m = top_m

        self.key_proj = nn.Linear(d, self.d_k, bias=False)
        self.q_proj = nn.Linear(d, self.d_k, bias=False)
        self.write_k = nn.Linear(d, self.d_m, bias=False)
        self.write_v = nn.Linear(d, self.d_m, bias=False)
        self.tau_proj = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.tau_proj.weight)
        self.tau_0 = nn.Parameter(torch.tensor(0.30))
        self.kappa_ret = nn.Parameter(torch.tensor(8.0))
        self.tau_sm = nn.Parameter(torch.tensor(0.12))
        self.lambda_rec = nn.Parameter(torch.tensor(0.15))
        self.lambda_supp = nn.Parameter(torch.tensor(0.50))
        self.gamma_mli = nn.Parameter(torch.full((self.d_m,), 0.25))
        self.q_norm = RMSNorm(d)

    def forward_intra_sequence(
        self,
        h_dec_in: torch.Tensor,
        h_enc: torch.Tensor,
        g_sal: torch.Tensor,
        q1_w_slow: torch.Tensor,
        wht_fn,
        token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal intra-sequence MLI read + High-IDF InfoNCE aux loss.
        Returns (y_mli [B, T, d_m], infonce_loss)."""
        B, T, D = h_dec_in.shape
        Bs = self.seg_len
        n_seg = T // Bs
        if n_seg <= 1:
            return h_dec_in.new_zeros(B, T, self.d_m), h_dec_in.new_zeros(())

        # 1. BOS-masked peak selection per 32-token segment (t'=0 strictly excluded!)
        sal_score = g_sal[:, : n_seg * Bs].max(dim=-1).values.clone()  # [B, n_seg*Bs]
        sal_score[:, 0] = -1e9
        sal_seg = sal_score.view(B, n_seg, Bs)
        k_pk = min(self.top_k_peaks, Bs - 1)
        _, rel_idx = torch.topk(sal_seg, k=k_pk, dim=-1)  # [B, n_seg, k_pk]
        seg_base = (torch.arange(n_seg, device=h_dec_in.device) * Bs).view(1, n_seg, 1)
        peak_idx = (seg_base + rel_idx).reshape(B, -1).clamp(min=1)  # [B, N_slots], all >= 1
        N_slots = min(peak_idx.shape[1], 128)
        peak_idx = peak_idx[:, :N_slots]
        slot_seg = (peak_idx // Bs)  # [B, N_slots]

        # 2. Entity-context keys at t'-1, values at t' (exact causal pairing)
        prev_idx = (peak_idx - 1).unsqueeze(-1).expand(-1, -1, D)
        curr_idx = peak_idx.unsqueeze(-1).expand(-1, -1, D)
        h_prev = h_dec_in.gather(1, prev_idx)  # [B, N_slots, D]
        h_curr = h_enc.gather(1, curr_idx)     # [B, N_slots, D]

        k_slot = F.normalize(self.key_proj(h_prev).float(), dim=-1)  # [B, N_slots, d_k]
        k_w = wht_fn(
            F.normalize(self.write_k(h_prev).float().view(B, N_slots, self.h_slow, self.dh), dim=-1)
        )  # [B, N_slots, H_slow, dh]
        v_w = wht_fn(
            self.write_v(h_curr).float().view(B, N_slots, self.h_slow, self.dh)
        )  # [B, N_slots, H_slow, dh]

        # 3. Causal query & strict seg(s) < floor(t/Bs) mask (causal_leak == 0.0)
        q_slot = F.normalize(self.q_proj(h_dec_in).float(), dim=-1)  # [B, T, d_k]
        sim = torch.bmm(q_slot, k_slot.transpose(1, 2))              # [B, T, N_slots]
        t_pos = torch.arange(T, device=h_dec_in.device).view(1, T, 1)
        t_seg = t_pos // Bs
        causal_ok = slot_seg.unsqueeze(1) < t_seg                    # [B, T, N_slots]
        age = (t_pos - peak_idx.unsqueeze(1)).clamp(min=0).float()
        a_s = sim - F.softplus(self.lambda_rec) * torch.log1p(age)
        a_s = a_s.masked_fill(~causal_ok, -1e9)

        has_any = causal_ok.any(dim=-1, keepdim=True)                # [B, T, 1]
        M = min(self.top_m, N_slots)
        top_a, top_i = torch.topk(a_s, k=M, dim=-1)                  # [B, T, M]
        tau_sm = self.tau_sm.float().clamp(0.05, 0.15)
        sm_w = F.softmax(top_a / tau_sm, dim=-1)                     # [B, T, M]
        max_sim = sim.gather(2, top_i).max(dim=-1, keepdim=True).values
        tau_dyn = (self.tau_0.float() + self.tau_proj(self.q_norm(h_dec_in)).float()).clamp(0.15, 0.70)
        g_rel = torch.sigmoid(self.kappa_ret.float() * (max_sim - tau_dyn)) * has_any.float()
        w_m = g_rel * sm_w                                           # [B, T, M]

        # 4. WHT64-domain rank-1 readout -> single inverse WHT64 back to canonical space
        # Gather K_m, V_m: [B, T, M, H_slow, dh]
        flat_i = top_i.reshape(B, T * M)
        k_m = k_w.gather(1, flat_i.view(B, T * M, 1, 1).expand(-1, -1, self.h_slow, self.dh)).view(B, T, M, self.h_slow, self.dh)
        v_m = v_w.gather(1, flat_i.view(B, T * M, 1, 1).expand(-1, -1, self.h_slow, self.dh)).view(B, T, M, self.h_slow, self.dh)
        q_w = q1_w_slow.transpose(1, 2).float()                      # [B, T, H_slow, dh]
        dots = (k_m * q_w.unsqueeze(2)).sum(dim=-1)                  # [B, T, M, H_slow]
        y_w = (w_m.unsqueeze(-1).unsqueeze(-1) * dots.unsqueeze(-1) * v_m).sum(dim=2)  # [B, T, H_slow, dh]
        y_canon = wht_fn(y_w).reshape(B, T, self.d_m)
        y_out = self.gamma_mli.view(1, 1, -1).float() * y_canon

        # 5. Cross-segment InfoNCE on rare/content repeated tokens (masking same-ID false negatives)
        nce_loss = h_dec_in.new_zeros(())
        if self.training and token_ids is not None:
            if self.is_byte_level:
                # UTF-8 Byte-Level (vocab=256): match repeated 4-byte causal n-grams (non-whitespace current byte)
                t0 = token_ids.to(torch.int64)
                t1 = F.pad(t0[:, :-1], (1, 0), value=0)
                t2 = F.pad(t0[:, :-2], (2, 0), value=0)
                t3 = F.pad(t0[:, :-3], (3, 0), value=0)
                match_ids = (t3 << 24) | (t2 << 16) | (t1 << 8) | t0
                rare_ok = (t0 > 32) & (t1 > 32) & (t2 > 32)
            else:
                match_ids = token_ids
                rare_ok = token_ids >= 512
            slot_toks = match_ids.gather(1, peak_idx)                # [B, N_slots]
            same_id = (match_ids.unsqueeze(2) == slot_toks.unsqueeze(1)) & causal_ok & rare_ok.unsqueeze(2)
            has_pos = same_id.any(dim=-1)                            # [B, T]
            if has_pos.any():
                # First matching slot as positive, mask other same-ID slots out of negatives
                pos_idx = same_id.float().argmax(dim=-1)             # [B, T]
                logits_nce = sim / 0.07
                neg_mask = (~causal_ok) | (same_id & (F.one_hot(pos_idx, N_slots) == 0))
                logits_nce = logits_nce.masked_fill(neg_mask, -1e9)
                nce_loss = F.cross_entropy(logits_nce[has_pos], pos_idx[has_pos])
        return y_out, nce_loss


class LowRankEvoAdapter(nn.Module):
    """Fixed-Budget Tier-4 LoRA Adapter (r=16, zero-init B -> 0.000000 diff when inactive)."""
    def __init__(self, d_in: int, d_out: int, rank: int = 16):
        super().__init__()
        self.lora_A = nn.Parameter(torch.randn(rank, d_in) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))


def tangent_delta_loss(pred_delta: torch.Tensor, target_delta: torch.Tensor) -> torch.Tensor:
    """Tangent-Delta auxiliary loss (0.5*(1-cos) + 0.5*LinearCKA, RMSNorm-only, zero BatchNorm)."""
    p = pred_delta.float().reshape(-1, pred_delta.shape[-1])
    t = target_delta.detach().float().reshape(-1, target_delta.shape[-1])
    cos_loss = (1.0 - F.cosine_similarity(p, t, dim=-1)).mean()
    # Centered Linear CKA on [N, D]
    pc = p - p.mean(dim=0, keepdim=True)
    tc = t - t.mean(dim=0, keepdim=True)
    pt = pc.T @ tc
    pp = pc.T @ pc
    tt = tc.T @ tc
    cka = (pt * pt).sum() / (torch.sqrt((pp * pp).sum() * (tt * tt).sum()).clamp(min=1e-8))
    return 0.5 * cos_loss + 0.5 * (1.0 - cka)


class NoesisV1Model(nn.Module):
    """Official Noesis v1 Causal Language Model (kasumi-1-137M / Mikage-1-3B)."""
    def __init__(
        self,
        vocab: int = 32000,
        d: int = 2816,
        C: int = 4,
        n_heads: int = 44,
        n_experts: int = 28,
        use_ckpt: bool = False,
        ckpt_coarse_from: int = 6,
    ):
        super().__init__()
        self.vocab, self.d, self.C, self.n_heads = vocab, d, C, n_heads
        self.use_ckpt, self.ckpt_coarse_from = use_ckpt, ckpt_coarse_from

        d_ff_enc = int(d * 1.25)        # 3520
        d_ff_dec = int(d * 1.50)        # 4224 
        d_ff_sh = int(d * 0.375)        # 1056
        d_ff_ex = int(d * 0.375)        # 1056 (1 Sh + Top-2/28 -> active 1.125d = 3168)
        r_film = min(448, d // 6)       # FiLM bottleneck rank cap

        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)

        # 01: Fine Encoder (1L @ T)
        self.enc_blocks = nn.ModuleList([
            GatedDeltaRuleV2Block(d, n_heads, SwiGLU(d, d_ff_enc), dual_read=True),
        ])

        # Axis Y: Block-wise C=4 compress (reused for zero-lag causal chord!)
        self.compress = nn.Linear(C * d, d, bias=False)
        self.compress_norm = RMSNorm(d)
        self.part_norm = RMSNorm(d)

        # 02: Coarse Core (9L @ T/4: 4 DeltaRule+W2 + 3 DeltaRule + 2 SO(8), all 28-expert Aux-Free MoE)
        self.coarse_blocks = nn.ModuleList([
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=True),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=False),
            DoubleHouseholderSO8BlockV2(d, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts)),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=True),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=False),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=True),
            DoubleHouseholderSO8BlockV2(d, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts)),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=False),
            GatedDeltaRuleV2Block(d, n_heads, AuxFreeCoarseMoEV2(d, d_ff_sh, d_ff_ex, n_experts), dual_read=True),
        ])
        self.coarse_norm = RMSNorm(d)

        # 03: Causal-Chord-FiLM Zero-Lag Causal Chord Bridge + Fine-Conditional FiLM (r <= 448)
        self.bos_coarse = nn.Parameter(torch.zeros(1, 1, d))
        self.ctx_split = nn.Linear(d, C * d, bias=False)
        self.ctx_norm = RMSNorm(d)
        self.chord_down = nn.Linear(d, r_film, bias=False)
        self.chord_up = nn.Linear(r_film, d, bias=False)
        self.gamma_chord = nn.Parameter(torch.full((d,), 0.2))

        self.film_h_norm = RMSNorm(d)
        self.film_c_norm = RMSNorm(d)
        self.film_in = nn.Linear(2 * d, r_film, bias=False)
        self.film_out = nn.Linear(r_film, 2 * d, bias=False)
        self.ctx_gate = nn.Parameter(torch.full((d,), 0.2))
        self.beta_gate = nn.Parameter(torch.zeros(d))

        # 04: Fine Decoder (3L @ T, all SwiGLU 1.50d=4224)
        self.dec_blocks = nn.ModuleList([
            GatedDeltaRuleV2Block(d, n_heads, SwiGLU(d, d_ff_dec), dual_read=True),
            DoubleHouseholderSO8BlockV2(d, SwiGLU(d, d_ff_dec)),
            GatedDiagSSMBlock(d, d_ff_dec),
        ])
        # Tier-3 Latent MLI Bridge (read-only model weights; 0.000000 diff when detached)
        h_slow = max(1, n_heads // 3)
        self.mli = Tier3LatentMLI(d, h_slow, d // n_heads, is_byte_level=(vocab == 256))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

        # Train-only auxiliary heads (0 B / 0 FLOPs at inference)
        self.mtp_proj = nn.Linear(d, d, bias=False)
        self.jepa_norm = RMSNorm(d)
        self.jepa_pred = nn.Sequential(
            nn.Linear(d, d // 2, bias=False),
            nn.SiLU(),
            nn.Linear(d // 2, d, bias=False),
        )

    def _apply_blk(self, blk: nn.Module, x: torch.Tensor, do_ckpt: bool) -> torch.Tensor:
        if do_ckpt and self.training:
            return checkpoint(blk, x, use_reentrant=False)
        return blk(x)

    def forward(self, x: torch.Tensor, return_aux: bool = False, use_mli: bool = True) -> dict:
        B, T = x.shape
        C, D = self.C, self.d
        pad = (-T) % C
        xp = F.pad(x, (0, pad), value=0) if pad > 0 else x
        Tp = xp.shape[1]
        M = Tp // C

        h = self.emb(xp)
        if self.vocab == 256:
            h = _octonion_byte_embed(h)
        for blk in self.enc_blocks:
            h = self._apply_blk(blk, h, self.use_ckpt)
        h_enc = h
        enc_g_sal = self.enc_blocks[0].last_g_sal

        # Axis Y: Block-wise compress -> exact u_m AND strict causal intra-chunk partial sums u_part(m, r)
        h_chunks = h.view(B, M, C, D)
        W_blocks = self.compress.weight.view(D, C, D)  # [D_out, C, D_in]
        h_c = h_chunks.permute(2, 0, 1, 3).reshape(C, B * M, D)
        w_c = W_blocks.permute(1, 2, 0).to(h.dtype)  # [C, D_in, D_out]
        p = torch.bmm(h_c, w_c).view(C, B, M, D).permute(1, 2, 0, 3)  # [B, M, C, D]
        u_surf = self.compress_norm(p.sum(dim=2))                # [B, M, D]
        u_part = self.part_norm(torch.cumsum(p, dim=2)).view(B, Tp, D)  # strict causal j <= r!

        u = u_surf
        for i, blk in enumerate(self.coarse_blocks):
            do_ckpt = (i >= self.ckpt_coarse_from)
            u = self._apply_blk(blk, u, do_ckpt)
        u = self.coarse_norm(u)

        bos = self.bos_coarse.expand(B, 1, -1).to(u.dtype)
        ctx_lag = self.ctx_norm(self.ctx_split(torch.cat([bos, u[:, :-1]], dim=1)).view(B, Tp, D))
        c = ctx_lag + torch.tanh(self.gamma_chord).view(1, 1, -1) * self.chord_up(F.silu(self.chord_down(u_part)))

        # Fine-Conditional FiLM
        film_in = torch.cat([self.film_h_norm(h), self.film_c_norm(c)], dim=-1)
        dg, db = self.film_out(F.silu(self.film_in(film_in))).chunk(2, dim=-1)
        h = h + torch.tanh(self.ctx_gate.view(1, 1, -1) + dg) * c + torch.tanh(self.beta_gate).view(1, 1, -1) * db
        h_dec_in = h

        mli_nce_loss = h.new_zeros(())
        if use_mli and enc_g_sal is not None:
            def _mli_cb(q1_w_slow, wht_fn):
                nonlocal mli_nce_loss
                y_mli, nce = self.mli.forward_intra_sequence(
                    h_dec_in, h_enc, enc_g_sal, q1_w_slow, wht_fn, token_ids=xp
                )
                mli_nce_loss = nce
                return y_mli
            h = self.dec_blocks[0](h, mli_fn=_mli_cb)
        else:
            h = self._apply_blk(self.dec_blocks[0], h, self.use_ckpt)
        for blk in self.dec_blocks[1:]:
            h = self._apply_blk(blk, h, self.use_ckpt)

        h_out = self.norm(h[:, :T])
        out = {"h_out": h_out}
        if not self.training:
            out["logits"] = self.head(h_out)
        if return_aux:
            out["u_coarse"] = u
            out["u_surf"] = u_surf
            out["mli_nce_loss"] = mli_nce_loss
            # BOS-safe target-rate salience loss across all 9 Delta blocks: 0.05 * (mean(g_sal[:, 1:]) - 0.15)^2
            sal_means = []
            for blk in list(self.enc_blocks) + list(self.coarse_blocks) + list(self.dec_blocks):
                if isinstance(blk, GatedDeltaRuleV2Block) and blk.last_g_sal is not None and blk.last_g_sal.shape[1] > 1:
                    sal_means.append(blk.last_g_sal[:, 1:].mean())
            out["sal_rate_loss"] = (
                0.05 * (torch.stack(sal_means).mean() - 0.15) ** 2 if sal_means else h_out.new_zeros(())
            )
            if M > 1:
                delta_target = u_surf[:, 1:] - u_surf[:, :-1]
                delta_pred = self.jepa_pred(self.jepa_norm(u[:, :-1]))
                out["jepa_loss"] = tangent_delta_loss(delta_pred, delta_target)
            else:
                out["jepa_loss"] = h_out.new_zeros(())
        # Release block-level graph references immediately to prevent autograd VRAM retention
        for blk in list(self.enc_blocks) + list(self.coarse_blocks) + list(self.dec_blocks):
            if isinstance(blk, GatedDeltaRuleV2Block):
                blk.last_g_sal = None
        return out

    def persistent_state_bytes(self, fp8_matrix: bool = True) -> int:
        dh = self.d // self.n_heads
        n_delta = 9  # 1 Enc + 7 Coarse + 1 Dec
        n_so8 = 3    # 2 Coarse + 1 Dec
        n_ssm = 1    # 1 Dec
        mat_bytes = n_delta * (self.n_heads * dh * dh) * (1 if fp8_matrix else 2)
        other_elem = n_delta * (9 * self.d) + n_so8 * (self.d // 8) * 64 + n_ssm * (4 * self.d) + self.C * self.d
        scale_bytes = n_delta * self.n_heads * 4 if fp8_matrix else 0
        return mat_bytes + scale_bytes + other_elem * 2


def mikage_1_3b(
    use_ckpt: bool = False,
    ckpt_coarse_from: int = 99,
) -> "NoesisV1Model":
    """Official Mikage-1-3B (Noesis v1): 3.035B params, UTF-8 Byte-Level Unit-Octonion S^7 (vocab=256),
    28-Expert Aux-Free Coarse-MoE, Ho-Kalman Dual-Read DeltaRule, End-to-End Tier-3 Latent MLI, 2.26 MB O(1) GPU state."""
    return NoesisV1Model(
        vocab=256,
        d=2816,
        C=4,
        n_heads=44,
        n_experts=28,
        use_ckpt=use_ckpt,
        ckpt_coarse_from=ckpt_coarse_from,
    )


if __name__ == "__main__":
    with torch.device("meta"):
        m3 = mikage_1_3b()
    tot_p = sum(p.numel() for p in m3.parameters())
    print(
        f"[Mikage-1-3B Noesis v1] total_params={tot_p/1e9:.4f}B | vocab=256 (Unit-Octonion S^7) | "
        f"O(1) GPU state (FP8)={m3.persistent_state_bytes(True)/1e6:.2f} MB | KV=0 B | Attention-Free"
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = NoesisV1Model(vocab=256, d=256, C=4, n_heads=4, n_experts=8, use_ckpt=False, ckpt_coarse_from=99).to(dev).float().eval()
    x1 = torch.randint(0, 256, (2, 64), device=dev)
    for cut in [33, 34, 35, 36]:  # test ALL 4 mod-4 chunk boundaries!
        x2 = x1.clone()
        x2[:, cut:] = (x2[:, cut:] + 7) % 256
        with torch.no_grad():
            leak = (ms(x1)["logits"][:, :cut] - ms(x2)["logits"][:, :cut]).abs().max().item()
        print(f"  [Causality cut={cut} (mod4={cut%4})] causal_leak={leak:.2e} (PASS={leak == 0.0})")
        assert leak == 0.0
    print("[Mikage-3B Noesis v1] ALL UNIT & CAUSALITY CHECKS PASSED!")


def encode_utf8_bytes(text: str) -> list[int]:
    """Encode a UTF-8 string directly into byte IDs in [0, 255]."""
    return list(text.encode("utf-8"))


def decode_utf8_bytes(byte_ids: list[int]) -> str:
    """Decode byte IDs in [0, 255] into a UTF-8 string."""
    return bytes(int(b) & 0xFF for b in byte_ids).decode("utf-8", errors="replace")


def load_noesis_v1_checkpoint(
    st_path: str | Path,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
    dtype: torch.dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    vocab: int = 256,
    d: int = 768,
    C: int = 4,
    n_heads: int = 12,
    n_experts: int = 14,
) -> NoesisV1Model:
    """Load a Noesis v1 safetensors checkpoint (e.g. kasumi-1-137m-1217.safetensors)."""
    from safetensors.torch import load_file

    st_path = Path(st_path)
    model = NoesisV1Model(
        vocab=vocab,
        d=d,
        C=C,
        n_heads=n_heads,
        n_experts=n_experts,
        use_ckpt=False,
        ckpt_coarse_from=99,
    )
    raw = load_file(str(st_path))
    sd = model.state_dict()
    for k, v in raw.items():
        if k not in sd:
            continue
        tgt = sd[k]
        if tuple(v.shape) == tuple(tgt.shape):
            sd[k] = v.to(tgt.dtype)
        elif k == "bos_coarse":
            sd[k] = v.view(tgt.shape).to(tgt.dtype)
        elif k.endswith(".ffn.w12") or k.endswith(".ffn.w3"):
            sd[k] = v.transpose(1, 2).contiguous().to(tgt.dtype)
        elif v.ndim == 2 and tgt.ndim == 3 and tgt.shape[1] == 1:
            sd[k] = v.unsqueeze(1).contiguous().to(tgt.dtype)
        elif v.numel() == tgt.numel():
            sd[k] = v.view(tgt.shape).to(tgt.dtype)
        else:
            raise RuntimeError(f"Shape mismatch on {k}: ckpt={tuple(v.shape)} vs model={tuple(tgt.shape)}")
    if "head.weight" not in raw and "emb.weight" in sd:
        sd["head.weight"] = sd["emb.weight"]
    model.load_state_dict(sd, strict=False)
    return model.to(device=device, dtype=dtype).eval()
