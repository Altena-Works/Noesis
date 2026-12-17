"""Exact Pure-PyTorch Reference Oracle for noesis_ops (FP32 / BF16 parity baseline)."""
from __future__ import annotations
import torch
import torch.nn.functional as F


def gated_delta_rule_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    alpha: torch.Tensor, beta: torch.Tensor,
    h0: torch.Tensor | None = None,
    chunk_size: int = 32,
    return_final_state: bool = False,
):
    """Exact Chunkwise Parallel WY Gated Delta-Rule (supports beta in (0, 2) Householder)."""
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    pad = (-T) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        alpha = F.pad(alpha, (0, pad), value=1.0)
        beta = F.pad(beta, (0, pad), value=0.0)
    Tp = k.shape[2]
    Nc = Tp // chunk_size
    Bc = chunk_size

    qc = q.float().view(B, H, Nc, Bc, dk)
    kc = k.float().view(B, H, Nc, Bc, dk)
    vc = v.float().view(B, H, Nc, Bc, dv)
    ac = alpha.float().view(B, H, Nc, Bc).clamp(1e-4, 1.0)
    bc = beta.float().view(B, H, Nc, Bc)

    g = torch.cumsum(torch.log(ac), dim=-1)
    gamma = torch.exp(g)
    diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    mask_strict = torch.tril(torch.ones(Bc, Bc, device=q.device, dtype=torch.bool), diagonal=-1)
    mask_causal = torch.tril(torch.ones(Bc, Bc, device=q.device, dtype=torch.bool), diagonal=0)
    decay_strict = torch.exp(diff.clamp(-30.0, 30.0)) * mask_strict
    decay_causal = torch.exp(diff.clamp(-30.0, 30.0)) * mask_causal

    KK = torch.matmul(kc, kc.transpose(-2, -1))
    M = torch.eye(Bc, device=q.device, dtype=torch.float32) + (bc.unsqueeze(-1) * decay_strict * KK)
    U_loc = torch.linalg.solve_triangular(M, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True)
    W_loc = torch.linalg.solve_triangular(M, (bc * gamma).unsqueeze(-1) * kc, upper=False, unitriangular=True)

    QK_dec = torch.matmul(qc, kc.transpose(-2, -1)) * decay_causal
    gamma_end = gamma[..., -1:]
    k_decay_to_end = (gamma_end / gamma.clamp(min=1e-12)).unsqueeze(-1) * kc

    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32) if h0 is None else h0.float()
    outs = []
    for c in range(Nc):
        U_c = U_loc[:, :, c] - torch.matmul(W_loc[:, :, c], S.transpose(-2, -1))
        O_c = torch.matmul(gamma[:, :, c].unsqueeze(-1) * qc[:, :, c], S.transpose(-2, -1)) + torch.matmul(QK_dec[:, :, c], U_c)
        outs.append(O_c)
        S = gamma_end[:, :, c].unsqueeze(-1) * S + torch.matmul(U_c.transpose(-2, -1), k_decay_to_end[:, :, c])
    out = torch.cat(outs, dim=2)[:, :, :T, :].to(v.dtype)
    if return_final_state:
        return out, S
    return out


def sequential_gated_delta_rule_ref(q, k, v, alpha, beta, h0=None):
    """Exact sequential O(1)-state oracle for verifying seq == par."""
    B, H, T, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros(B, H, dv, dk, device=q.device, dtype=torch.float32) if h0 is None else h0.float().clone()
    outs = []
    for t in range(T):
        qt, kt, vt = q[:, :, t].float(), k[:, :, t].float(), v[:, :, t].float()
        at = alpha[:, :, t].float().clamp(1e-4, 1.0).unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, :, t].float().unsqueeze(-1)
        S = at * S
        sk = torch.matmul(S, kt.unsqueeze(-1)).squeeze(-1)
        u = bt * (vt - sk)
        S = S + torch.matmul(u.unsqueeze(-1), kt.unsqueeze(-2))
        outs.append(torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1))
    return torch.stack(outs, dim=2).to(v.dtype), S


def double_householder_so8_scan_ref(u1, u2, h0, s0=None, return_final_state: bool = False):
    """Exact Double-Householder SO(8) parallel prefix scan."""
    u1f = F.normalize(u1.float(), dim=-1)
    u2f = F.normalize(u2.float(), dim=-1)
    eye = torch.eye(8, device=u1.device, dtype=torch.float32)
    H1 = eye - 2.0 * u1f.unsqueeze(-1) * u1f.unsqueeze(-2)
    H2 = eye - 2.0 * u2f.unsqueeze(-1) * u2f.unsqueeze(-2)
    cur = torch.matmul(H2, H1)
    T = cur.shape[1]
    step = 1
    while step < T:
        cur = torch.cat([cur[:, :step], torch.matmul(cur[:, step:], cur[:, :-step])], dim=1)
        step <<= 1
    if s0 is not None:
        cur = torch.matmul(cur, s0.float().unsqueeze(1))
    h = torch.matmul(cur, h0.float().view(1, 1, -1, 8, 1)).squeeze(-1).to(u1.dtype)
    if return_final_state:
        return h, cur[:, -1]
    return h


def gated_diag_ssm_scan_ref(a, b, h0=None, return_final_state: bool = False):
    cur_a, cur_b = a.float(), b.float()
    if h0 is not None:
        cur_b = cur_b.clone()
        cur_b[:, 0] = cur_b[:, 0] + cur_a[:, 0] * h0.float()
    T = a.shape[1]
    step = 1
    while step < T:
        new_a = cur_a[:, step:] * cur_a[:, :-step]
        new_b = cur_a[:, step:] * cur_b[:, :-step] + cur_b[:, step:]
        cur_a = torch.cat([cur_a[:, :step], new_a], dim=1)
        cur_b = torch.cat([cur_b[:, :step], new_b], dim=1)
        step <<= 1
    if return_final_state:
        return cur_b.to(b.dtype), cur_b[:, -1]
    return cur_b.to(b.dtype)


def chunked_ce_zloss_ref(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
    z_loss_weight: float = 1e-4, ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact full-logits oracle returning (ce_loss, total_loss_with_z)."""
    logits = F.linear(hidden.reshape(-1, hidden.shape[-1]), weight).float()
    tgt = targets.reshape(-1)
    mask = (tgt != ignore_index)
    ce = F.cross_entropy(logits, tgt, ignore_index=ignore_index, reduction="mean")
    if z_loss_weight > 0.0 and mask.any():
        lse = torch.logsumexp(logits[mask], dim=-1)
        z_loss = z_loss_weight * (lse ** 2).mean()
    else:
        z_loss = logits.new_zeros(())
    return ce, ce + z_loss
