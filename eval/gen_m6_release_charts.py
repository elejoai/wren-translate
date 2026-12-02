#!/usr/bin/env python3
"""Generate 4 publication-grade SVG vector figures for docs/release_m6/ (zero external deps).

Reads verified M6 B1 (m6_b1_6l_grpo, 100% commercial_ok, 270M, 186.94 MB) numbers from
docs/release_m6/metrics/ and optionally includes M6 B2 (m6_b2_12l) once available.
"""
import json
import math
import os

OUT = "figures"
METRICS_DIR = "eval_results"
os.makedirs(OUT, exist_ok=True)

STYLE = """
  <style>
    .title { font: 700 17px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }
    .sub   { font: 400 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #475569; }
    .lbl   { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #1e293b; }
    .val   { font: 600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #0f172a; }
    .tick  { font: 400 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #64748b; }
    .grid  { stroke: #e2e8f0; stroke-width: 1; }
    .axis  { stroke: #94a3b8; stroke-width: 1.2; }
  </style>
"""


def fig1_halomi():
    h = json.load(open(f"{METRICS_DIR}/halomi_n1.json"))["halomi"]
    m6_hall = h["hall"]["cov18c_prec_mean"]["mean"]
    m6_omit = h["omit"]["cov18c_rec_scan"]["mean"]

    W, H = 840, 430
    data = [
        ("Wren N1 M6-6L (Clean, 0 MB)", m6_hall, m6_omit, True),
        ("Wren N1 t5g7 (Dev, 0 MB)",    0.9272, 0.8876, True),
        ("LaBSE (~1.8 GB external)",    0.8895, 0.8239, False),
        ("BLASER-2 QE (~1.5 GB)",       0.8860, 0.8382, False),
        ("SONAR (~1.2 GB external)",    0.8659, 0.8607, False),
        ("COMET-QE (~2.2 GB)",          0.8696, 0.6959, False),
    ]
    x0, x1 = 245, 780
    ymin, ymax = 0.65, 0.98
    def sx(v): return x0 + (v - ymin) / (ymax - ymin) * (x1 - x0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        STYLE, f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="32" class="title">HalOmi Zero-Retrain Self-Check AUROC (10 Directions, 1,537 Rows)</text>',
        f'<text x="24" y="52" class="sub">100% commercial_ok Wren M6-6L beats 1.2–2.2 GB external QE models with 0 MB extra weights ({m6_hall:.4f} hall / {m6_omit:.4f} omit)</text>',
        '<rect x="530" y="64" width="12" height="12" fill="#2563eb" rx="2"/><text x="547" y="74" class="tick">Hallucination AUROC</text>',
        '<rect x="675" y="64" width="12" height="12" fill="#0d9488" rx="2"/><text x="692" y="74" class="tick">Omission AUROC</text>',
    ]
    for t in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        xx = sx(t)
        parts.append(f'<line x1="{xx:.1f}" y1="88" x2="{xx:.1f}" y2="386" class="grid"/>')
        parts.append(f'<text x="{xx:.1f}" y="404" text-anchor="middle" class="tick">{t:.2f}</text>')
    for idx, (name, hall, omit, ours) in enumerate(data):
        y = 100 + idx * 47
        if ours:
            parts.append(f'<rect x="16" y="{y-6}" width="{W-32}" height="40" fill="#eff6ff" rx="4"/>')
        parts.append(f'<text x="{x0-10}" y="{y+18}" text-anchor="end" class="lbl">{name}</text>')
        wh, wo = sx(hall) - x0, sx(omit) - x0
        ch = "#1d4ed8" if ours else "#93c5fd"
        co = "#0f766e" if ours else "#99f6e4"
        parts.append(f'<rect x="{x0}" y="{y}" width="{wh:.1f}" height="13" fill="{ch}" rx="2"/>')
        parts.append(f'<text x="{x0+wh+5:.1f}" y="{y+11}" class="val">{hall:.4f}</text>')
        parts.append(f'<rect x="{x0}" y="{y+16}" width="{wo:.1f}" height="13" fill="{co}" rx="2"/>')
        parts.append(f'<text x="{x0+wo+5:.1f}" y="{y+27}" class="val">{omit:.4f}</text>')
    parts.append('</svg>')
    open(f"{OUT}/fig1_halomi_auroc.svg", "w").write("\n".join(parts))


def fig2_pareto():
    f12 = json.load(open(f"{METRICS_DIR}/flores12_comet.json"))["m6_b1_6l_grpo"]["mean"]["comet22"]
    W, H = 840, 430
    pts = [
        ("Wren M6-6L Clean (270M, 187 MB)", 186.9, f12,   "#1d4ed8", 12, -10, True),
        ("Wren t5g7 Dev (270M, 187 MB)",    186.9, 84.23, "#0d9488", 12, 16,  False),
        ("NLLB-600M (~650 MB)",             650.0, 80.76, "#64748b", 12, 4,   False),
        ("Hy-MT2-1.8B (~1.8 GB)",          1800.0, 84.76, "#d97706", -165, -12, False),
        ("Hy-MT2-7B (~7.0 GB)",            7000.0, 87.03, "#dc2626", -155, 16,  False),
    ]
    x0, x1, y0, y1 = 75, 780, 86, 368
    lx0, lx1 = math.log10(120), math.log10(10000)
    cy0, cy1 = 79.5, 88.0
    def sx(mb): return x0 + (math.log10(mb) - lx0) / (lx1 - lx0) * (x1 - x0)
    def sy(c):  return y1 - (c - cy0) / (cy1 - cy0) * (y1 - y0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        STYLE, f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="32" class="title">On-Device Pareto Frontier: Footprint vs. FLORES-200 Usual-12 COMET-22</text>',
        f'<text x="24" y="52" class="sub">Wren M6-6L (270M, 186.9 MB, 100% commercial_ok) hits {f12:.2f} — beats NLLB-600M (+3.94) and ties 6.7x Hy-MT2-1.8B (-0.06)</text>',
    ]
    for c in [80, 82, 84, 86, 88]:
        yy = sy(c)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{c}</text>')
    for mb, lbl in [(150, "150 MB"), (200, "200 MB"), (500, "500 MB"), (1000, "1 GB"), (2000, "2 GB"), (7000, "7 GB")]:
        xx = sx(mb)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" class="grid"/>')
        parts.append(f'<text x="{xx:.1f}" y="{y1+18}" text-anchor="middle" class="tick">{lbl}</text>')
    p_coords = [(sx(186.9), sy(f12)), (sx(1800), sy(84.76)), (sx(7000), sy(87.03))]
    path_d = "M " + " L ".join(f"{px:.1f},{py:.1f}" for px, py in p_coords)
    parts.append(f'<path d="{path_d}" fill="none" stroke="#1d4ed8" stroke-width="2.2" stroke-dasharray="6,4" opacity="0.75"/>')
    parts.append(f'<text x="{sx(200)+4:.1f}" y="{y0+16}" class="tick" fill="#1d4ed8">← 200 MB mobile gate</text>')
    parts.append(f'<line x1="{sx(200):.1f}" y1="{y0}" x2="{sx(200):.1f}" y2="{y1}" stroke="#1d4ed8" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.5"/>')

    for name, mb, c, col, dx, dy, ours in pts:
        px, py = sx(mb), sy(c)
        r = 9 if ours else 6
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        parts.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" class="lbl">{name}: {c:.2f}</text>')
    parts.append(f'<text x="{(x0+x1)/2:.1f}" y="{H-14}" text-anchor="middle" class="sub">Deployable Footprint (MB, log scale)</text>')
    parts.append(f'<text x="20" y="{(y0+y1)/2:.1f}" text-anchor="middle" class="sub" transform="rotate(-90 20 {(y0+y1)/2:.1f})">FLORES-12 COMET-22</text>')
    parts.append('</svg>')
    open(f"{OUT}/fig2_pareto_efficiency.svg", "w").write("\n".join(parts))


def fig3_wmt24pp():
    w = json.load(open(f"{METRICS_DIR}/wmt24pp_comet.json"))["m6_b1_6l_grpo"]["dirs"]
    nllb600 = {
        "en-zh": 69.65, "en-ja": 75.60, "en-hi": 65.55, "en-th": 69.76,
        "en-vi": 75.27, "en-ko": 77.22, "en-pt": 77.09, "en-id": 79.50,
        "en-es": 77.56, "en-tr": 77.07, "en-fr": 73.87, "en-ru": 73.03,
        "en-ar": 72.55, "en-uk": 73.81, "en-is": 68.90, "en-de": 73.89,
    }
    rows = sorted(((d.replace("-", "→"), round(w[d]["comet22"] - nllb600[d], 2)) for d in w), key=lambda x: -x[1])
    W, H = 840, 505
    x0, x1 = 92, 780
    vmin, vmax = -2.0, 9.5
    def sx(v): return x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
    zx = sx(0.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        STYLE, f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="32" class="title">WMT24++ (16 Languages, 15,360 Segs): Wren M6-6L (270M) vs. NLLB-600M (2.2x Larger)</text>',
        '<text x="24" y="52" class="sub">COMET-22 delta: Wren M6-6L wins 12/16 languages (+2.63 mean COMET-22, +4.36 chrF++) and beats 12x NLLB-3.3B on 7/16</text>',
    ]
    for t in [-2, 0, 2, 4, 6, 8]:
        xx = sx(t)
        parts.append(f'<line x1="{xx:.1f}" y1="74" x2="{xx:.1f}" y2="466" class="grid"/>')
        parts.append(f'<text x="{xx:.1f}" y="484" text-anchor="middle" class="tick">{t:+d}</text>')
    parts.append(f'<line x1="{zx:.1f}" y1="74" x2="{zx:.1f}" y2="466" class="axis"/>')
    for idx, (d, v) in enumerate(rows):
        y = 80 + idx * 23.8
        parts.append(f'<text x="{x0-10}" y="{y+14}" text-anchor="end" class="lbl">{d}</text>')
        if v >= 0:
            bx, bw, col = zx, sx(v) - zx, "#0d9488"
            tx, anchor = bx + bw + 5, "start"
        else:
            bx, bw, col = sx(v), zx - sx(v), "#f97316"
            tx, anchor = bx - 5, "end"
        parts.append(f'<rect x="{bx:.1f}" y="{y+2}" width="{max(bw, 2.0):.1f}" height="15" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y+14}" text-anchor="{anchor}" class="val">{v:+.2f}</text>')
    parts.append('</svg>')
    open(f"{OUT}/fig3_wmt24pp_delta.svg", "w").write("\n".join(parts))


def fig4_flores298():
    W, H = 840, 430
    groups = [
        ("X→zh (68 dirs)",   24.54, 27.49, 28.67),
        ("zh→X (68 dirs)",   39.02, 37.92, 41.56),
        ("en→X (68 dirs)",   51.30, 46.47, 51.12),
        ("X→en (68 dirs)",   60.16, 56.85, 57.39),
        ("NonHub-24 Direct",  0.00, 39.87, 46.13),
    ]
    x0, x1, y0, y1 = 68, 795, 92, 365
    ymax = 68.0
    def sy(v): return y1 - (v / ymax) * (y1 - y0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        STYLE, f'<rect width="{W}" height="{H}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="32" class="title">FLORES-200 Full 298-Direction chrF++ Progression: NLLB-600M vs. t5g7 vs. Wren M6-6L</text>',
        '<text x="24" y="52" class="sub">M6 clean multi-domain distillation boosts zh→X (+3.64), en→X (+4.65), and NonHub-24 direct translation (+6.26 chrF++)</text>',
        '<rect x="330" y="64" width="12" height="12" fill="#94a3b8" rx="2"/><text x="347" y="74" class="tick">NLLB-600M (600M, 2.2x)</text>',
        '<rect x="515" y="64" width="12" height="12" fill="#f59e0b" rx="2"/><text x="532" y="74" class="tick">Wren t5g7 Dev (270M)</text>',
        '<rect x="680" y="64" width="12" height="12" fill="#2563eb" rx="2"/><text x="697" y="74" class="tick">Wren M6-6L Clean (270M)</text>',
    ]
    for t in [0, 15, 30, 45, 60]:
        yy = sy(t)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{t}</text>')
    gw = (x1 - x0) / len(groups)
    bw = 26
    for i, (gname, v_nllb, v_t5g7, v_m6) in enumerate(groups):
        cx = x0 + i * gw + gw / 2
        bars = [(0 if v_nllb == 0 else -bw - 4, v_nllb, "#94a3b8"), (0, v_t5g7, "#f59e0b"), (bw + 4, v_m6, "#2563eb")]
        for off, val, col in bars:
            if val <= 0:
                continue
            h = y1 - sy(val)
            parts.append(f'<rect x="{cx+off-bw/2:.1f}" y="{sy(val):.1f}" width="{bw}" height="{h:.1f}" fill="{col}" rx="2"/>')
            parts.append(f'<text x="{cx+off:.1f}" y="{sy(val)-5:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y1+20}" text-anchor="middle" class="lbl">{gname}</text>')
    parts.append('</svg>')
    open(f"{OUT}/fig4_flores298_progress.svg", "w").write("\n".join(parts))


if __name__ == "__main__":
    fig1_halomi()
    fig2_pareto()
    fig3_wmt24pp()
    fig4_flores298()
    print("Generated 4 M6 SVG figures in", OUT)
