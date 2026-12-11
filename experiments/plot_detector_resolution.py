"""Export comparison tables and charts from the detector resolution study."""

import argparse
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path("results/detector_resolution_study")
PANELS = (
    ("lucid_original", "test", "LUCID · özgün test (150)"),
    ("el_etiketli", "val", "Elle etiketli LRO · doğrulama (229)"),
    ("robbins", "test", "Robbins · test (450)"),
)
COLORS = {"unfiltered": "#1769a6", "broader_radial": "#ac5617"}


def render(path, frame, title, dimension, ticks, metrics):
    height = 95 + 250 * len(metrics)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#192738">',
    ]

    def label(x, y, value, size=14, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(value)}</text>')

    label(32, 36, title, 26)
    for index, (profile, color) in enumerate(COLORS.items()):
        x = 34 + 210 * index
        svg.append(f'<rect x="{x}" y="57" width="17" height="12" fill="{color}"/>')
        label(x + 24, 68, profile, 15)

    for row, (metric, heading, maximum) in enumerate(metrics):
        for col, (source, split, panel) in enumerate(PANELS):
            view = frame.loc[frame.source.eq(source) & frame.split.eq(split)]
            left, top = 65 + 395 * col, 122 + 250 * row
            bottom = top + 155
            label(left, top - 12, f"{panel} · {heading}" if len(metrics) > 1 else panel, 13)
            for step in range(5):
                y = bottom - step * 155 / 4
                svg.append(f'<path d="M{left},{y} h318" stroke="#dbe3ec"/>')
                label(left - 8, y + 4, f"{step * maximum * 25:g}%", 11, "end")
            positions = [left + 30 + index * 129 for index in range(len(ticks))]
            for x, (_, text) in zip(positions, ticks):
                label(x, bottom + 21, text, 13, "middle")
            for index, (profile, color) in enumerate(COLORS.items()):
                scores = view.loc[view.profile.eq(profile)].set_index(dimension)[metric]
                points = [(x, bottom - scores.loc[key] * 155 / maximum) for x, (key, _) in zip(positions, ticks)]
                if dimension == "size":
                    for x, y in points:
                        svg.append(f'<rect x="{x-29+30*index}" y="{y}" width="27" height="{bottom-y}" fill="{color}"/>')
                else:
                    coordinates = " ".join(f"{x},{y}" for x, y in points)
                    svg.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="3"/>')
                    for x, y in points:
                        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
    svg.append("</g></svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    root = parser.parse_args().out
    frame = pd.concat([
        pd.read_csv(root / f"metrics_{stage}.csv").assign(stage=stage)
        for stage in ("development", "heldout")
    ], ignore_index=True)
    primary = frame.query("iou == 0.50 and size == 'all'")
    primary.to_csv(root / "primary_metrics.csv", index=False)
    frame.query("size != 'all'").to_csv(root / "size_metrics.csv", index=False)
    frame.query("size == 'all'").to_csv(root / "iou_metrics.csv", index=False)
    render(root / "resolution.svg", primary, "Çözünürlüğe göre mikro F1 · IoU 0,50",
           "resolution", [(224, "224 px"), (448, "448 px"), (672, "672 px")], [("f1", "F1", 0.20)])
    render(root / "iou.svg", frame.query("resolution == 224 and size == 'all'"), "IoU duyarlılığı · 224 px",
           "iou", [(0.25, "0,25"), (0.50, "0,50"), (0.75, "0,75")], [("f1", "F1", 0.20)])
    render(root / "size.svg", frame.query("resolution == 224 and iou == 0.50 and size != 'all'"),
           "Krater boyutuna göre kesinlik, duyarlılık ve F1 · 224 px",
           "size", [("small", "Küçük"), ("medium", "Orta"), ("large", "Büyük")],
           [("precision", "Kesinlik", 0.50), ("recall", "Duyarlılık", 0.40), ("f1", "F1", 0.40)])


if __name__ == "__main__":
    main()
