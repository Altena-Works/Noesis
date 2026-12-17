# Noesis v1

Official PyTorch reference implementation, Triton kernels, training & evaluation suite, formal Lean 4 proofs, and technical report for **Noesis v1** — a strictly **Attention-Free**, **Tokenizer-Free (UTF-8 Byte-Level)**, **O(1) Constant-Memory (`0 B` KV-Cache)** language model architecture developed by **Altena Works**.

- **Pretrained Weights & Model Card**: [4ltena/kasumi-1-137M](https://huggingface.co/4ltena/kasumi-1-137M) (`kasumi-1-137m-1217.safetensors`)
- **Native C++ / CUDA / GGUF Inference Engine**: [Altena-Works/llama.cpp-noesis](https://github.com/Altena-Works/llama.cpp-noesis)
- **Technical Report**: [Noesis_v1_Technical_Report.pdf](docs/Noesis_v1_Technical_Report.pdf) · [Markdown](docs/Noesis_v1_Technical_Report.md)

![Noesis v1 Architecture](docs/assets/fig_noesis_v1_architecture.png)

---

## Key Specifications

| Specification | `kasumi-1-137M` (Noesis v1) | `Mikage-1-3B` (Noesis v1) |
|---|---|---|
| **Paradigm** | **Attention-Free** · `0 B` KV-Cache · `0` RoPE | **Attention-Free** · `0 B` KV-Cache · `0` RoPE |
| **Input / Output** | **Tokenizer-Free UTF-8 Byte-Level** (`vocab = 256`, Unit-Octonion S⁷) | **Tokenizer-Free UTF-8 Byte-Level** (`vocab = 256`, Unit-Octonion S⁷) |
| **Total Parameters** | **137.4M** | **3.04B** |
| **Topology** | **13L Hourglass** (`1` Fine Enc + `9` Coarse Core @ `C = 4` + `3` Fine Dec) | **13L Hourglass** (`1` Fine Enc + `9` Coarse Core @ `C = 4` + `3` Fine Dec) |
| **Hidden Dim / Heads** | `d = 768`, `H = 12` (`d_h = 64`) | `d = 2816`, `H = 44` (`d_h = 64`) |
| **Core Sequence Mixers** | Ho-Kalman Dual-Read Gated DeltaRule + Orthogonal H₆₄ WHT + Double-Householder SO(8) + Gated Diag-SSM | Same |
| **Coarse-Core FFN** | Aux-Loss-Free Coarse-MoE (`1` Shared + `14` Routed Top-2) | Aux-Loss-Free Coarse-MoE (`1` Shared + `28` Routed Top-2) |
| **Long-Range Memory** | End-to-End Weight-Integrated **Tier-3 Latent MLI** (`B_s = 32`) | End-to-End Weight-Integrated **Tier-3 Latent MLI** (`B_s = 32`) |
| **Persistent O(1) State** | **601.9 KiB** (FP8) / **1.01 MiB** (BF16) | **1.62 MiB** (FP8) / **2.26 MiB** (BF16) |

---

## Pretraining Evaluation (`kasumi-1-137m-1217`)

Evaluated on [`kasumi-1-137m-1217.safetensors`](https://huggingface.co/4ltena/kasumi-1-137M/blob/main/kasumi-1-137m-1217.safetensors) (`2.0B` UTF-8 bytes ≈ `0.54B` BPE-equivalent tokens) under a unified zero-shot length-normalized NLL protocol (`N = 200` per suite across 8 benchmarks).

![kasumi-1-137M (1217) 8-Benchmark Comparison](docs/assets/fig_kasumi1_1217_benchmark_comparison.png)

| Model | Training Scale | ARC-E | ARC-C | HellaSwag | PIQA | WinoGrande | BoolQ | MMLU-STEM | Terminal-CLI | Macro Avg (8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`kasumi-1-137M` (`1217`)** | **0.54B tok-eq** *(2.0B bytes)* | 36.5% | 17.5% | 35.0% | 50.5% | **55.0%** | **64.0%** | 23.5% | 58.0% | **42.5%** |
| Cerebras-256M | 5.1B tok | 29.0% | 22.5% | 33.0% | 65.5% | 49.5% | 63.0% | 22.0% | 60.0% | 43.1% |
| GPT-2-124M | 40B tok | 29.0% | 22.0% | 30.5% | 62.5% | 49.5% | 63.5% | 29.0% | 51.0% | 42.1% |
| Mamba-130M | 300B tok | 34.0% | 21.0% | 35.5% | 65.0% | 47.0% | 63.5% | 30.0% | 66.0% | 45.2% |
| SmolLM2-135M | 2T tok | 42.0% | 27.0% | 39.5% | 70.0% | 51.5% | 48.5% | 29.0% | 67.0% | 46.8% |

---

## Quickstart (PyTorch)

```bash
pip install -e ".[train]"
python scripts/generate.py --prompt "The capital of France is " --max-new-bytes 120
```

Or load `kasumi-1-137m-1217.safetensors` directly in Python:

```python
import torch
from noesis import encode_utf8_bytes, load_noesis_v1_checkpoint

model = load_noesis_v1_checkpoint("kasumi-1-137m-1217.safetensors")
x = torch.tensor([encode_utf8_bytes("Hello, Noesis!")], device="cuda")
logits = model(x, return_aux=False, use_mli=True)["logits"]
```

### Reproduce 8-Benchmark Evaluation

```bash
python eval/eval_expanded_benchmarks.py --ckpt kasumi-1-137m-1217.safetensors --tag 2.0B --n-std 200 --n-cli 200
```

---

## Repository Structure

```text
├── noesis/                  # Official Noesis v1 PyTorch model & presets (kasumi-1-137M, Mikage-1-3B)
├── noesis_ops/              # Native Triton & reference kernels (DeltaRule, SO(8), Diag-SSM, Packed MoE)
├── scripts/generate.py      # Byte-level generation CLI (auto-downloads from HuggingFace)
├── train/                   # PyTorch training scripts
├── eval/                    # 8-benchmark evaluation harness
├── benchmarks/              # Evaluation results JSON
├── docs/                    # Technical Report (PDF/MD), config.json, architecture & benchmark figures
├── figs/                    # Benchmark figure generator
└── lean/                    # Lean 4 formal proofs for Noesis v1 invariants
```

---

## Citation

```bibtex
@techreport{altenaworks2026noesisv1,
  title   = {Noesis v1: An Attention-Free, Tokenizer-Free Byte-Level Architecture with O(1) Memory and End-to-End Latent Memory Index},
  author  = {Altena Works},
  year    = {2026},
  url     = {https://github.com/Altena-Works/Noesis}
}
```
