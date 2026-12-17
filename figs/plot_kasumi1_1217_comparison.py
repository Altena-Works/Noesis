"""
Generate publication-grade 8-Benchmark Comparison Chart (SVG + 2x PNG)
for the kasumi-1-137m-1217 (2.0B bytes / 0.54B BPE-eq tokens) checkpoint ONLY
(no 0.5B progression trajectory).

Design rules:
  - Pure white base (#FFFFFF), sharp 0px corners (rx="0")
  - Monochrome-first (#D4D4D4/#B0B0B0/#858585/#4F4F4F) + surgical muted blue (#4A7FD4 / #EDF3FB) for kasumi-1-137M
  - Light-weight main title (font-weight="300"), pure typographic top-right KPI strip (no card chrome)
  - Panel 01: Per-benchmark accuracy across all 8 suites (N=200/suite)
  - Panel 02: Data Efficiency (Macro Avg vs. Training Scale, single point for kasumi-1-137m-1217)
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "benchmarks" / "eval_expanded_8bench.json"
OUT_SVG = ROOT / "docs" / "assets" / "fig_kasumi1_1217_benchmark_comparison.svg"
OUT_PNG = ROOT / "docs" / "assets" / "fig_kasumi1_1217_benchmark_comparison.png"

SUITES = [
    ("arc_easy", "ARC-Easy"),
    ("arc_challenge", "ARC-Chall."),
    ("hellaswag", "HellaSwag"),
    ("piqa", "PIQA"),
    ("winogrande", "WinoGrande"),
    ("boolq", "BoolQ"),
    ("mmlu_stem", "MMLU-STEM"),
    ("terminal_cli", "Terminal-CLI"),
]

# Baselines ordered by training tokens (ascending)
BASELINES = [
    ("Cerebras-256M", "Cerebras-256M (5.1B)", 5.1, "#D4D4D4"),
    ("GPT-2-124M", "GPT-2-124M (40B)", 40.0, "#B0B0B0"),
    ("Mamba-130M", "Mamba-130M (300B)", 300.0, "#858585"),
    ("SmolLM2-135M", "SmolLM2-135M (2T)", 2000.0, "#4F4F4F"),
]

HERO_KEY = "kasumi-1-137M (2.0B)"
HERO_TOK_B = 0.54


def build_svg(data: dict) -> str:
    models = data["models"]
    km = models[HERO_KEY]

    W, H = 1360, 660
    font = "'Segoe UI', 'Inter', 'Helvetica Neue', Arial, sans-serif"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        "<style>",
        f"  text {{ font-family: {font}; fill: #1A1A1A; }}",
        "  .title { font-size: 26px; font-weight: 300; letter-spacing: -0.3px; }",
        "  .sec-num { font-size: 12px; font-weight: 600; fill: #4A7FD4; }",
        "  .sec-title { font-size: 13px; font-weight: 500; fill: #1A1A1A; }",
        "  .sec-tag { font-size: 11px; font-weight: 400; fill: #636363; }",
        "  .kpi-val { font-size: 20px; font-weight: 500; fill: #1A1A1A; }",
        "  .kpi-val-acc { font-size: 20px; font-weight: 600; fill: #4A7FD4; }",
        "  .kpi-lbl { font-size: 10px; font-weight: 400; fill: #636363; letter-spacing: 0.4px; }",
        "  .axis { font-size: 11px; fill: #636363; }",
        "  .cat { font-size: 11.5px; font-weight: 500; fill: #1A1A1A; }",
        "  .val-k { font-size: 10.5px; font-weight: 600; fill: #4A7FD4; }",
        "  .val-b { font-size: 10px; font-weight: 400; fill: #555555; }",
        "  .leg { font-size: 11px; fill: #333333; }",
        "</style>",
    ]

    # Header: light-weight title + pure typographic KPI strip (no card chrome)
    parts.append('<text x="40" y="48" class="title">kasumi-1-137M (1217) · 8-Benchmark Comparison</text>')

    kpis = [
        (f"{km['macro_avg_8']:.1f}%", "MACRO AVG (8)", True),
        (f"{km['boolq']['acc']:.1f}%", "BOOLQ (#1)", True),
        (f"{km['winogrande']['acc']:.1f}%", "WINOGRANDE (#1)", True),
        (f"{HERO_TOK_B:.2f}B", "BPE-EQ TOKENS", False),
    ]
    kx = 842
    for idx, (val, lbl, accent) in enumerate(kpis):
        cls = "kpi-val-acc" if accent else "kpi-val"
        parts.append(f'<text x="{kx}" y="40" class="{cls}">{val}</text>')
        parts.append(f'<text x="{kx}" y="55" class="kpi-lbl">{lbl}</text>')
        if idx < len(kpis) - 1:
            parts.append(f'<line x1="{kx + 114}" y1="22" x2="{kx + 114}" y2="56" stroke="#E4E4E4" stroke-width="1"/>')
        kx += 126

    parts.append('<line x1="40" y1="72" x2="1320" y2="72" stroke="#DCDCDC" stroke-width="1"/>')

    # Legend row (ordered by training scale, ascending)
    legend_items = [
        ("kasumi-1-137M · 1217 (2.0B bytes / 0.54B tok-eq)", "#4A7FD4", True),
    ] + [(lbl, col, False) for _, lbl, _, col in BASELINES]

    lx = 40
    ly = 98
    for lbl, col, is_hero in legend_items:
        parts.append(f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="0" fill="{col}"/>')
        fw = ' font-weight="600"' if is_hero else ""
        parts.append(f'<text x="{lx + 17}" y="{ly}" class="leg"{fw}>{lbl}</text>')
        lx += 312 if is_hero else 190

    # ================= PANEL 01: Grouped Bar Chart (8 Benchmarks) =================
    p1_x, p1_y, p1_w, p1_h = 40, 126, 845, 490
    parts.append(f'<rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" rx="0" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>')
    parts.append(f'<text x="{p1_x + 16}" y="{p1_y + 26}" class="sec-num">01</text>')
    parts.append(f'<text x="{p1_x + 38}" y="{p1_y + 26}" class="sec-title">Per-Benchmark Accuracy</text>')
    parts.append(f'<text x="{p1_x + p1_w - 16}" y="{p1_y + 26}" text-anchor="end" class="sec-tag">N=200 / SUITE · LENGTH-NORM NLL</text>')
    parts.append(f'<line x1="{p1_x}" y1="{p1_y + 38}" x2="{p1_x + p1_w}" y2="{p1_y + 38}" stroke="#EAEAEA" stroke-width="1"/>')

    gx0, gy0, gw, gh = p1_x + 48, p1_y + 62, p1_w - 68, p1_h - 112
    y_max = 80.0

    for yv in range(0, 81, 20):
        yy = gy0 + gh - (yv / y_max) * gh
        stroke = "#DCDCDC" if yv == 0 else "#F0F0F0"
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'<text x="{gx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yv}%</text>')

    series = [(HERO_KEY, "#4A7FD4", True)] + [(k, col, False) for k, _, _, col in BASELINES if k in models]
    n_groups = len(SUITES)
    n_ser = len(series)
    group_w = gw / n_groups
    bar_w = min(14.0, (group_w - 20.0) / n_ser)
    bar_gap = 2.0
    cluster_w = n_ser * bar_w + (n_ser - 1) * bar_gap

    for gi, (skey, sname) in enumerate(SUITES):
        cx = gx0 + (gi + 0.5) * group_w
        bx_start = cx - cluster_w / 2.0

        # Subtle highlight band on #1 suites (WinoGrande & BoolQ)
        if skey in ("winogrande", "boolq"):
            parts.append(
                f'<rect x="{gx0 + gi * group_w + 3:.1f}" y="{gy0}" width="{group_w - 6:.1f}" height="{gh}" rx="0" fill="#EDF3FB" opacity="0.55"/>'
            )

        for si, (mkey, col, is_hero) in enumerate(series):
            acc = models[mkey][skey]["acc"]
            bh = (acc / y_max) * gh
            bx = bx_start + si * (bar_w + bar_gap)
            by = gy0 + gh - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="0" fill="{col}"/>')
            if is_hero:
                parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val-k">{acc:.1f}</text>')

        parts.append(f'<text x="{cx:.1f}" y="{gy0 + gh + 20}" text-anchor="middle" class="cat">{sname}</text>')

    # ================= PANEL 02: Data Efficiency (Single Point, No Progression) =================
    p2_x, p2_y, p2_w, p2_h = 905, 126, 415, 490
    parts.append(f'<rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" rx="0" fill="#FFFFFF" stroke="#DCDCDC" stroke-width="1"/>')
    parts.append(f'<text x="{p2_x + 16}" y="{p2_y + 26}" class="sec-num">02</text>')
    parts.append(f'<text x="{p2_x + 38}" y="{p2_y + 26}" class="sec-title">Data Efficiency</text>')
    parts.append(f'<text x="{p2_x + p2_w - 16}" y="{p2_y + 26}" text-anchor="end" class="sec-tag">MACRO AVG VS. TOKENS</text>')
    parts.append(f'<line x1="{p2_x}" y1="{p2_y + 38}" x2="{p2_x + p2_w}" y2="{p2_y + 38}" stroke="#EAEAEA" stroke-width="1"/>')

    sx0, sy0, sw, sh = p2_x + 48, p2_y + 62, p2_w - 72, p2_h - 112
    log_min, log_max = math.log10(0.25), math.log10(4500.0)
    sy_min, sy_max = 39.0, 49.0

    def map_x(tok_b: float) -> float:
        return sx0 + (math.log10(tok_b) - log_min) / (log_max - log_min) * sw

    def map_y(avg: float) -> float:
        return sy0 + sh - (avg - sy_min) / (sy_max - sy_min) * sh

    for yv in [40, 42, 44, 46, 48]:
        yy = map_y(yv)
        parts.append(f'<line x1="{sx0}" y1="{yy:.1f}" x2="{sx0 + sw}" y2="{yy:.1f}" stroke="#F0F0F0" stroke-width="1"/>')
        parts.append(f'<text x="{sx0 - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis">{yv}%</text>')
    # Bottom axis line
    parts.append(f'<line x1="{sx0}" y1="{sy0 + sh:.1f}" x2="{sx0 + sw}" y2="{sy0 + sh:.1f}" stroke="#DCDCDC" stroke-width="1"/>')

    for xv, xlbl in [(0.5, "0.5B"), (5.0, "5B"), (50.0, "50B"), (500.0, "500B"), (2000.0, "2T")]:
        xx = map_x(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{sy0}" x2="{xx:.1f}" y2="{sy0 + sh}" stroke="#F2F2F2" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{sy0 + sh + 18}" text-anchor="middle" class="axis">{xlbl}</text>')
    parts.append(f'<text x="{sx0 + sw / 2:.1f}" y="{sy0 + sh + 36}" text-anchor="middle" class="sec-tag">TRAINING SCALE (BPE-EQ TOKENS, LOG)</text>')

    # Subtle horizontal reference line from kasumi-1-137M (42.5%) to GPT-2 (40B)
    kx_p = map_x(HERO_TOK_B)
    ky_p = map_y(km["macro_avg_8"])
    gpt2_x = map_x(40.0)
    parts.append(
        f'<line x1="{kx_p + 8:.1f}" y1="{ky_p:.1f}" x2="{gpt2_x:.1f}" y2="{ky_p:.1f}" stroke="#4A7FD4" stroke-width="1" stroke-dasharray="4,3" opacity="0.65"/>'
    )
    parts.append(
        f'<text x="{map_x(18.0):.1f}" y="{ky_p - 7:.1f}" text-anchor="middle" class="val-k">74x fewer tokens</text>'
    )

    # Plot baselines
    base_offsets = {
        "Cerebras-256M": (0, -13, "middle"),
        "GPT-2-124M": (10, 4, "start"),
        "Mamba-130M": (0, -13, "middle"),
        "SmolLM2-135M": (-8, -13, "end"),
    }
    for bkey, _, btok, bcol in BASELINES:
        if bkey not in models:
            continue
        bx = map_x(btok)
        by = map_y(models[bkey]["macro_avg_8"])
        parts.append(f'<rect x="{bx - 4.5:.1f}" y="{by - 4.5:.1f}" width="9" height="9" rx="0" fill="{bcol}" stroke="#1A1A1A" stroke-width="0.8"/>')
        dx, dy, anch = base_offsets[bkey]
        parts.append(f'<text x="{bx + dx:.1f}" y="{by + dy:.1f}" text-anchor="{anch}" class="val-b">{bkey} ({models[bkey]["macro_avg_8"]:.1f}%)</text>')

    # Plot single hero point: kasumi-1-137M (1217)
    parts.append(f'<rect x="{kx_p - 6:.1f}" y="{ky_p - 6:.1f}" width="12" height="12" rx="0" fill="#4A7FD4"/>')
    parts.append(f'<text x="{kx_p - 6:.1f}" y="{ky_p + 21:.1f}" text-anchor="start" class="val-k">kasumi-1-137M ({km["macro_avg_8"]:.1f}%)</text>')
    parts.append(f'<text x="{kx_p - 6:.1f}" y="{ky_p + 34:.1f}" text-anchor="start" class="axis">0.54B tok-eq (2.0B bytes)</text>')

    # Footer
    parts.append(
        '<text x="40" y="642" class="sec-tag">'
        'Noesis v1 · Attention-Free · 0 B KV-Cache · UTF-8 Byte Unit-Octonion S7 (vocab=256) · Checkpoint: kasumi-1-137m-1217 (2.0B bytes)'
        '</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_png(svg_path: pathlib.Path, png_path: pathlib.Path, width: int = 1360, height: int = 660):
    try:
        import cairosvg  # type: ignore
        cairosvg.svg2png(url=str(svg_path), write_to=str(png_path), scale=2.0)
        print(f"Rendered 2x PNG via cairosvg -> {png_path}")
        return
    except Exception:
        pass
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=2)
            page.goto(svg_path.as_uri())
            page.screenshot(path=str(png_path), full_page=True)
            browser.close()
        print(f"Rendered 2x PNG via playwright -> {png_path}")
        return
    except Exception as e:
        print(f"playwright failed: {e}", file=sys.stderr)
    edge = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        subprocess.run(
            [
                str(edge), "--headless", "--disable-gpu", "--hide-scrollbars",
                f"--window-size={width},{height}", "--force-device-scale-factor=2",
                f"--screenshot={png_path}", svg_path.as_uri(),
            ],
            check=True,
        )
        print(f"Rendered 2x PNG via Edge headless -> {png_path}")
        return
    raise RuntimeError("No SVG->PNG renderer available")


def main():
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    svg = build_svg(data)
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Wrote SVG -> {OUT_SVG}")
    render_png(OUT_SVG, OUT_PNG)


if __name__ == "__main__":
    main()
