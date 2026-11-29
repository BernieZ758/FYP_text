"""Zero-dependency SVG chart generator for FYP reports and presentations."""
from pathlib import Path
from typing import Dict, List


METHOD_LABELS = {
    "ce": "CE (Baseline)",
    "cb_focal": "CB-Focal",
    "logit_adj": "Logit Adj.",
    "fbl": "FBL (Cheung'22)",
    "kps": "KPS+GA (Cheung'23)",
    "gcl": "GCL (Cheung'22)",
    "ce_h2t": "H2T (Cheung'24)",
    "gcl_h2t": "GCL + H2T",
    "gcl_vgh2t": "Ours (GCL + VG-H2T)",
}


def render_method_comparison_svg(
    summary_rows: List[Dict[str, object]],
    title: str,
    out_path: Path,
) -> None:
    """Render grouped bar chart comparing Unhappy Recall, Unhappy F1, and Macro-F1 across methods."""
    width = 920
    row_h = 52
    top_pad = 85
    bottom_pad = 50
    left_pad = 210
    right_pad = 80
    chart_w = width - left_pad - right_pad
    height = top_pad + len(summary_rows) * row_h + bottom_pad

    colors = {
        "unhappy_recall": "#E05A47",  # Coral Red
        "unhappy_f1": "#2B6CB0",      # Deep Blue
        "macro_f1": "#2F855A",        # Emerald Green
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{width // 2}" y="32" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="bold" fill="#1A202C">{title}</text>',
        # Legend
        f'<rect x="{left_pad}" y="48" width="14" height="14" rx="2" fill="{colors["unhappy_recall"]}"/>',
        f'<text x="{left_pad + 20}" y="60" font-family="Segoe UI, Arial" font-size="12" fill="#2D3748">Unhappy Recall (%)</text>',
        f'<rect x="{left_pad + 165}" y="48" width="14" height="14" rx="2" fill="{colors["unhappy_f1"]}"/>',
        f'<text x="{left_pad + 185}" y="60" font-family="Segoe UI, Arial" font-size="12" fill="#2D3748">Unhappy F1 (%)</text>',
        f'<rect x="{left_pad + 315}" y="48" width="14" height="14" rx="2" fill="{colors["macro_f1"]}"/>',
        f'<text x="{left_pad + 335}" y="60" font-family="Segoe UI, Arial" font-size="12" fill="#2D3748">Macro-F1 (%)</text>',
    ]

    # Grid lines
    for pct in (0, 20, 40, 60, 80, 100):
        x = left_pad + (pct / 100.0) * chart_w
        lines.append(
            f'<line x1="{x:.1f}" y1="{top_pad - 8}" x2="{x:.1f}" y2="{height - bottom_pad}" stroke="#E2E8F0" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{x:.1f}" y="{height - bottom_pad + 20}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="11" fill="#718096">{pct}%</text>'
        )

    for i, row in enumerate(summary_rows):
        y0 = top_pad + i * row_h
        m_key = str(row["method"])
        label = METHOD_LABELS.get(m_key, m_key)
        is_ours = m_key == "gcl_vgh2t"
        weight = "bold" if is_ours else "normal"
        bg = "#F7FAFC" if i % 2 == 1 else "#FFFFFF"
        if is_ours:
            bg = "#EBF8FF"
        lines.append(f'<rect x="15" y="{y0 - 4}" width="{width - 30}" height="{row_h - 4}" rx="4" fill="{bg}"/>')
        lines.append(
            f'<text x="{left_pad - 12}" y="{y0 + 24}" text-anchor="end" font-family="Segoe UI, Arial" font-size="13" font-weight="{weight}" fill="#1A202C">{label}</text>'
        )

        for b_idx, metric in enumerate(("unhappy_recall", "unhappy_f1", "macro_f1")):
            val = float(row[metric]) * 100.0
            bw = max(2.0, (val / 100.0) * chart_w)
            by = y0 + 4 + b_idx * 13
            lines.append(
                f'<rect x="{left_pad}" y="{by}" width="{bw:.1f}" height="10" rx="2" fill="{colors[metric]}"/>'
            )
            lines.append(
                f'<text x="{left_pad + bw + 5:.1f}" y="{by + 9}" font-family="Segoe UI, Arial" font-size="10" font-weight="{weight}" fill="#2D3748">{val:.1f}</text>'
            )

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_ir_curve_svg(
    ir_points: List[float],
    series: Dict[str, List[float]],
    metric_label: str,
    title: str,
    out_path: Path,
) -> None:
    """Render line chart of tail performance across escalating Imbalance Ratios (IR)."""
    width, height = 760, 440
    left_pad, right_pad, top_pad, bottom_pad = 75, 195, 65, 60
    cw = width - left_pad - right_pad
    ch = height - top_pad - bottom_pad

    palette = {
        "ce": "#A0AEC0",
        "logit_adj": "#ED8936",
        "gcl": "#38A169",
        "gcl_h2t": "#805AD5",
        "gcl_vgh2t": "#E53E3E",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        f'<text x="{(left_pad + width - right_pad) // 2}" y="32" text-anchor="middle" font-family="Segoe UI, Arial" font-size="16" font-weight="bold" fill="#1A202C">{title}</text>',
    ]

    for pct in (0, 20, 40, 60, 80):
        y = top_pad + ch - (pct / 85.0) * ch
        lines.append(f'<line x1="{left_pad}" y1="{y:.1f}" x2="{left_pad + cw}" y2="{y:.1f}" stroke="#E2E8F0"/>')
        lines.append(
            f'<text x="{left_pad - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial" font-size="11" fill="#4A5568">{pct}%</text>'
        )

    n_pts = max(1, len(ir_points) - 1)
    xs = [left_pad + (i / n_pts) * cw for i in range(len(ir_points))]
    for x, ir in zip(xs, ir_points):
        lines.append(
            f'<text x="{x:.1f}" y="{top_pad + ch + 24}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" fill="#2D3748">IR={ir:g}</text>'
        )
    lines.append(
        f'<text x="{left_pad + cw / 2:.1f}" y="{height - 12}" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" font-weight="bold" fill="#2D3748">Training Imbalance Ratio (Max Head / Unhappy Tail)</text>'
    )
    lines.append(
        f'<text x="20" y="{top_pad + ch / 2:.1f}" transform="rotate(-90, 20, {top_pad + ch / 2:.1f})" text-anchor="middle" font-family="Segoe UI, Arial" font-size="12" font-weight="bold" fill="#2D3748">{metric_label}</text>'
    )

    leg_y = top_pad + 10
    for m_key, vals in series.items():
        color = palette.get(m_key, "#3182CE")
        stroke_w = "3.2" if m_key == "gcl_vgh2t" else "2.2"
        pts = []
        for x, v in zip(xs, vals):
            pct = min(85.0, max(0.0, v * 100.0))
            y = top_pad + ch - (pct / 85.0) * ch
            pts.append((x, y, v * 100.0))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_w}" points="{poly}"/>')
        for x, y, pct_v in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')

        lbl = METHOD_LABELS.get(m_key, m_key)
        lines.append(f'<line x1="{left_pad + cw + 16}" y1="{leg_y}" x2="{left_pad + cw + 38}" y2="{leg_y}" stroke="{color}" stroke-width="{stroke_w}"/>')
        lines.append(f'<text x="{left_pad + cw + 44}" y="{leg_y + 4}" font-family="Segoe UI, Arial" font-size="12" fill="#1A202C">{lbl}</text>')
        leg_y += 28

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
