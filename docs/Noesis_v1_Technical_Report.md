# Noesis v1: An Attention-Free, Tokenizer-Free Byte-Level Architecture with O(1) Memory and End-to-End Latent Memory Index

**Altena Works** · Technical Report (Preprint, December 2026)  
**Model Family**: `kasumi-1-137M` (`137.4M`) · `Mikage-1-3B` (`3.035B`)  
**Inference Engine**: `Altena-Works/llama.cpp-noesis` (Native C++ / GGUF / CUDA)

---

## Abstract

Autoregressive language models built on dense self-attention suffer from O(L) KV-cache memory growth and O(L²) prefill compute, creating a severe bottleneck for long-horizon agentic workflows where 91–99% of processed tokens are repeated context reads. Conversely, existing sub-quadratic and constant-memory architectures often rely on brittle subword tokenizers and lose sharp long-range associative recall once recurrent state capacity saturates.

We present **Noesis v1**, a strictly **Attention-Free**, **Tokenizer-Free (UTF-8 Byte-Level)** language model architecture with **`0 B` KV-cache** and strict **O(1) persistent state**. Noesis v1 combines five tightly integrated design choices: (1) a **Unit-Octonion (S⁷ ⊂ O) causal bigram byte embedding** (`vocab = 256`) that eliminates subword tokenization without losing local morphological composition; (2) a **13-layer `C = 4` Hourglass topology** (`1F + 9C + 3F`) that compresses early and concentrates reasoning depth in a 4×-compressed **Aux-Loss-Free Coarse-MoE** core bridged back to byte resolution via a **Zero-Lag Causal Chord + Fine-Conditional FiLM**; (3) **Ho-Kalman Multi-Scale Dual-Read Gated DeltaRule** with orthogonal **H₆₄ Walsh-Hadamard incoherence** and **Double-Householder SO(8)** norm-preserving orthogonal state transitions; (4) a **BOS-Safe Causal EMA Surprise Gate** on slow memory heads; and (5) an end-to-end weight-integrated **Tier-3 Latent Memory Index (MLI)** trained jointly with cross-segment 4-byte high-IDF InfoNCE. This preprint documents the complete Noesis v1 architecture and design rationale; empirical benchmark evaluations and final weights for `kasumi-1-137M` and `Mikage-1-3B` will be added upon completion of pretraining.

---

## 1. Motivation & Design Philosophy

Modern autonomous coding and reasoning agents spend the vast majority of their token budget re-reading long trajectories, tool outputs, and repository state (Zhou et al., 2026). Under standard Transformer attention, every additional turn expands the KV-cache linearly in sequence length, forcing aggressive context truncation or expensive prefix caching.

Noesis v1 is designed around three strict invariants:

1. **Zero KV-Cache (O(1) Persistent State)**: Every sequence-mixing layer maintains a fixed-size state independent of sequence length L (`601.9 KiB` FP8 for `kasumi-1-137M`; `2.26 MiB` FP8 for `Mikage-1-3B`).
2. **Compute Where Reasoning Lives**: Rather than running every layer at full byte resolution, Noesis v1 compresses early (`C = 4`) and allocates 9 of its 13 layers — plus all Mixture-of-Experts capacity — inside the compressed coarse core, cutting active FLOPs by more than half while preserving exact byte-level causality (`causal_leak == 0.0` at every mod-4 boundary).
3. **End-to-End Integrated Long-Range Memory**: External retrieval bolt-ons cannot be credited to the base model. Noesis v1 integrates **Tier-3 Latent MLI** directly into the model weights and forward pass so that surprise-gated episodic slots are learned end-to-end.

---

## 2. Architecture Overview

![Noesis v1 Architecture](assets/fig_noesis_v1_architecture.png)

### 2.1 Tokenizer-Free Unit-Octonion (S⁷) Byte Embedding

Given raw UTF-8 bytes `x_t ∈ {0, ..., 255}`, each embedding vector `e(x_t) ∈ R^d` is partitioned into `d / 8` octonions and projected onto the unit 7-sphere S⁷:

```text
a_t     = e(x_t) / ||e(x_t)||_2   ∈ (S⁷)^(d/8)
h_t^(0) = a_0                     (t = 0)
h_t^(0) = 0.5 * (a_t + a_t ★ a_{t-1})   (t ≥ 1)
```

where `★` denotes non-commutative, non-associative Fano-plane Cayley-Dickson octonion multiplication. Because `a_t ★ a_{t-1} ≠ a_{t-1} ★ a_t`, byte order is encoded algebraically at `t ≥ 1` with **zero RoPE** and **zero tokenizer overhead**, naturally supporting multilingual UTF-8 text, source code, and arbitrary byte streams.

### 2.2 Hourglass Topology (`1F + 9C + 3F`, `C = 4`) & Zero-Lag Causal Chord

Noesis v1 separates byte-level surface processing from deep semantic reasoning:

- **Stage 01 — Fine Encoder (1L @ T)**: One `GatedDeltaRule` Dual-Read block with dense SwiGLU (`1.25d`) extracts local byte representations `h_enc ∈ R^(T × d)`.
- **Block-Wise `C = 4` Compression & Causal Partial Sums**: The projection `W_comp ∈ R^(d × 4d)` is evaluated block-wise as `p_{m,r} = W_comp^(r) h_{4m+r}` (`r ∈ {0, 1, 2, 3}`). Summing across all 4 positions yields the coarse token `u_{surf,m} = RMSNorm(Σ_{r=0..3} p_{m,r})`, while the causal cumulative sum `u_{part,4m+r} = RMSNorm(Σ_{j=0..r} p_{m,j})` provides strictly causal intra-chunk context with **zero future leakage**.
- **Stage 02 — Coarse Core (9L @ T/4)**: Nine blocks operating at 4× compressed sequence length:
  - 4× Ho-Kalman Dual-Read `GatedDeltaRule` blocks (layers 0, 3, 5, 8)
  - 3× Single-Read `GatedDeltaRule` blocks (layers 1, 4, 7)
  - 2× `DoubleHouseholderSO8` blocks (layers 2, 6)
  - Every coarse layer uses an **Aux-Loss-Free Coarse-MoE** (`1` shared SwiGLU expert + `E` routed Top-2 experts balanced via dynamic bias updates without auxiliary load-balancing loss).
- **Stage 03 — Zero-Lag Causal Chord + Fine-Conditional FiLM**: To prevent the `C = 4` lag from starving fine-resolution prediction, the lagged coarse broadcast `c_lag` (shifted right by one chunk from a learned `bos_coarse` vector) is fused with a low-rank residual chord from `u_part` and injected via Fine-Conditional FiLM (`r ≤ 448`):

```text
c_t       = c_{lag,t} + tanh(γ_chord) ⊙ W_up · SiLU(W_down · u_{part,t})
h_{dec,t} = h_{enc,t} + tanh(γ_ctx + Δγ_t) ⊙ c_t + tanh(γ_β) ⊙ Δβ_t
```

- **Stage 04 — Fine Decoder (3L @ T)**: `GatedDeltaRule (Dual-Read + Tier-3 MLI)` → `DoubleHouseholderSO8` → `GatedDiagSSM`, each paired with dense SwiGLU (`1.50d`), followed by `RMSNorm` and the 256-way byte LM head.

### 2.3 Ho-Kalman Dual-Read DeltaRule, H₆₄ WHT & BOS-Safe Surprise Gate

Each `GatedDeltaRule` block partitions its `H` heads (`d_h = 64`) into fast local heads `H_fast` (`τ ∈ [2, 128]`) and slow long-range heads `H_slow = floor(H / 3)` (`τ ∈ [512, 16384]`). Normalized queries, keys, and values are rotated by the parameter-free, self-inverse orthogonal **Walsh-Hadamard transform H₆₄** to spread energy uniformly across state dimensions.

To protect slow memory heads from noisy/redundant bytes without introducing recurrent state dependence (preserving 100% parallel chunkwise WY training), a **BOS-Safe Causal EMA Surprise Gate** computes relative innovation `r_t = log(1 + ||x_t - x̄_{t-1}||_2 / (||x_t||_2 + ε))` (with `r_0 = 0`) and gates `β_slow` via `g_{sal,t} = σ(κ(r_t - θ) + W_sal · h_t)`.

Dual-Read layers perform a **write-once, read-twice** 2-hop associative lookup from the exact same matrix state `S_t` (`0 B` extra state): a low-rank projection of the normalized first-hop readout `o_1` refines the query `q_2 = norm(q_1 + α_q2 ⊙ Δq_2(o_1))`, and combines both hops via `y = y_1 + tanh(γ_2)·y_2 + tanh(γ_3)·(o_1 ⊙ o_2)`. Decoupling state writes from read-only refinement aligns with recent findings on memory-preserving hierarchical recursion (chitatap_lab, 2026).

### 2.4 Double-Householder SO(8) State Transitions

Three layers (2 coarse, 1 fine) employ **Double-Householder SO(8)** orthogonal rotations over `d / 8` independent 8D state vectors initialized at `h_0 ∈ R^((d/8) × 8)`. Each step applies two Householder reflections `Q_t = (I - 2·û_2·û_2ᵀ)(I - 2·û_1·û_1ᵀ) ∈ SO(8)`, guaranteeing exact L2 norm preservation (`||h_t||_2 = ||h_0||_2`) over arbitrarily long horizons without vanishing or exploding gradients. Readout uses bit-exact linearity fusion `z = 0.5 · (GELU(r) + GELU(-r))` where `r = W_{ro,in} · h_t`.

### 2.5 End-to-End Tier-3 Latent MLI

To bridge O(1) recurrent state capacity with exact long-range entity retrieval, `dec_blocks.0` integrates **Tier-3 Latent MLI** directly into the `H_slow` readout subspace. During training, each 32-byte segment (`B_s = 32`) selects its top-k surprise peaks (`t' ≥ 1`, BOS strictly masked), pairs context keys at `t' - 1` with values at `t'`, enforces strict cross-segment causality (`seg(s) < floor(t / B_s)`), and trains retrieval alignment jointly with a **4-byte high-IDF InfoNCE objective**. At inference, MLI operates over a fixed-capacity GPU-resident bank (`0 B` unbounded growth) and detaches cleanly (`0.0` numerical diff) when disabled.

---

## 3. Model Configurations

| Model | Params | `d` | `H` (`H_fast / H_slow`) | Experts (Top-2) | O(1) State (FP8 / BF16) | KV-Cache |
|---|---:|---:|---:|---:|---:|---:|
| **`kasumi-1-137M`** | **137.4M** | 768 | 12 (8 / 4) | 1 Sh + 14 Routed | **601.9 KiB** / 1.01 MiB | **0 B** |
| **`Mikage-1-3B`** | **3.035B** | 2816 | 44 (30 / 14) | 1 Sh + 28 Routed | **2.26 MiB** / 3.88 MiB | **0 B** |

---

## 4. Native Inference & Deployment

Noesis v1 ships with a standalone C++ / `ggml` / CUDA GGUF inference engine (**`Altena-Works/llama.cpp-noesis`**) supporting strict O(1) streaming generation directly on UTF-8 bytes without an external tokenizer.

---

## 5. Roadmap & Future Directions

- **Completion of Pretraining & Empirical Benchmarks**: Full multi-suite evaluation (ARC-Easy/Challenge, HellaSwag, PIQA, WinoGrande, BoolQ, MMLU-STEM, Terminal-CLI) and 1K → 1M long-range memory retention curves will be published upon completion of `kasumi-1-137M` (`2.0B bytes`) and `Mikage-1-3B` training.
- **Next-Generation Directions (Noesis v2/v3)**: Extending write-once Dual-Read into adaptive-depth read-only refinement (`p1-free` halting) and replacing fixed `C = 4` chunks with causal-EMA cosine-dissimilarity dynamic byte boundary routing (chitatap_lab, 2026).

---

## References

- **chitatap_lab (2026)**. *Decoupling Write Boundaries from Read Depth: Memory-Preserving Hierarchical Recursion for Language Modeling*. Zenodo, DOI: `10.5281/zenodo.25288871`.
- **Zhou et al. (2026)**. *Autoresearch Scaling: Depth, Reach, and Width Scaling Laws for Autonomous Research Agents*.
- **Yang et al. (2024)**. *Gated Delta Networks: Improving Mamba2 with Delta Rule*.
- **DeepSeek-AI (2024)**. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*.
