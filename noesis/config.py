"""Official model configuration presets for Noesis v1."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NoesisConfig:
    name: str
    arch_version: str = "v1"
    vocab_size: int = 256
    d_model: int = 768
    n_heads: int = 12
    head_dim: int = 64
    chunk_size: int = 4
    n_fine_enc: int = 1
    n_coarse: int = 9
    n_fine_dec: int = 3
    fine_enc_ffn_mult: float = 1.25
    fine_dec_ffn_mult: float = 1.50
    n_routed_experts: int = 14
    top_k: int = 2
    expert_ffn_mult: float = 0.375
    use_dual_read: bool = True
    use_zero_lag_chord: bool = True
    use_hadamard_h64: bool = True
    use_tier3_latent_mli: bool = True


KASUMI_1_137M = NoesisConfig(
    name="kasumi-1-137M",
    arch_version="v1",
    vocab_size=256,
    d_model=768,
    n_heads=12,
    n_routed_experts=14,
)

MIKAGE_1_3B = NoesisConfig(
    name="Mikage-1-3B",
    arch_version="v1",
    vocab_size=256,
    d_model=2816,
    n_heads=44,
    n_routed_experts=28,
)

PRESETS = {
    "kasumi-1-137M": KASUMI_1_137M,
    "Mikage-1-3B": MIKAGE_1_3B,
}
