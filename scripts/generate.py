"""Minimal UTF-8 byte-level generation CLI for Noesis v1 (kasumi-1-137M)."""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from noesis import decode_utf8_bytes, encode_utf8_bytes, load_noesis_v1_checkpoint  # noqa: E402


@torch.no_grad()
def generate(
    model,
    prompt: str,
    max_new_bytes: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.9,
    device: torch.device | str = "cuda",
) -> str:
    ids = encode_utf8_bytes(prompt)
    for _ in range(max_new_bytes):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x, return_aux=False, use_mli=True)["logits"][0, -1].float()
        if temperature <= 0.0:
            nxt = int(logits.argmax().item())
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_p, dim=-1)
            mask = cdf - sorted_p > top_p
            sorted_p = sorted_p.masked_fill(mask, 0.0)
            sorted_p /= sorted_p.sum()
            nxt = int(sorted_idx[torch.multinomial(sorted_p, 1)].item())
        ids.append(nxt)
    return decode_utf8_bytes(ids)


def main():
    ap = argparse.ArgumentParser(description="Generate text with kasumi-1-137M (Noesis v1)")
    ap.add_argument("--ckpt", type=str, default=None, help="Path to local .safetensors checkpoint")
    ap.add_argument("--repo-id", type=str, default="4ltena/kasumi-1-137M", help="HuggingFace repo if --ckpt omitted")
    ap.add_argument("--filename", type=str, default="kasumi-1-137m-1217.safetensors")
    ap.add_argument("--prompt", type=str, default="The capital of France is ")
    ap.add_argument("--max-new-bytes", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    args = ap.parse_args()

    if args.ckpt:
        ckpt_path = pathlib.Path(args.ckpt)
    else:
        from huggingface_hub import hf_hub_download
        ckpt_path = pathlib.Path(hf_hub_download(repo_id=args.repo_id, filename=args.filename))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_noesis_v1_checkpoint(ckpt_path, device=device)
    out = generate(
        model,
        prompt=args.prompt,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_p=args.top_p,
        device=device,
    )
    print(out)


if __name__ == "__main__":
    main()
