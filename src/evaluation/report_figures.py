"""Sonuç tabloları ve grafikleri (D30).

``run_evaluation`` çıktılarından (``image_metrics.csv``, ``subgroups.csv``,
``confirmatory_tests.csv``) rapor için PNG grafikler ve Markdown tablo üretir.

* ``fig_main_metrics.png``: kol başına sayım MAE, konum mikro F1 ve halüsinasyon
  payı; görüntü düzeyinde bootstrap %95 GA.
* ``fig_confirmatory.png``: 9 doğrulayıcı testin eşleştirilmiş fark tahmini ve GA'sı;
  Holm sonrası anlamlı olanlar dolu işaretli.
* ``fig_subgroups.png``: küçük/büyük ve örtüşen/yalnız krater recall'u.
* ``results_table.md``: birincil analiz özet tablosu.

Kullanım::

    python -m src.evaluation.report_figures --tables results/metrics --out results/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.statistical_analysis import bootstrap_mean_ci, bootstrap_micro_f1_ci  # noqa: E402

# Referans palet (açık zemin): tek seri = mavi, ikinci seri = turuncu; metin mürekkepleri.
SERIES = ("#257de0", "#f47230")
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
ARM_ORDER = ("B0", "B1", "B2", "B3", "B3-T", "K2", "K1")
SOURCE_ORDER = ("oracle", "hough", "corrupted")


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
        "text.color": TEXT, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False,
    })


def arm_sort_key(arm: str) -> tuple:
    for i, cond in sorted(enumerate(ARM_ORDER), key=lambda t: -len(t[1])):
        if arm == cond or arm.startswith(cond + "-"):
            src = arm[len(cond) + 1:]
            return (i, SOURCE_ORDER.index(src) if src in SOURCE_ORDER else -1, arm)
    return (len(ARM_ORDER), 0, arm)


def arm_metric_cis(metrics: pd.DataFrame, n_boot: int = 1000, seed: int = 2209) -> pd.DataFrame:
    """Birincil politika: kol başına nokta tahmini ve bootstrap GA."""
    prim = metrics[metrics["policy"] == "empty"]
    rows = []
    for arm in sorted(prim["arm"].unique(), key=arm_sort_key):
        g = prim[prim["arm"] == arm]
        cnt = g[g.question_type == "count"]["count_abs_error"].dropna()
        loc = g[g.question_type == "location"]
        row = {"arm": arm}
        if len(cnt):
            ci = bootstrap_mean_ci(cnt.to_numpy(), n_boot=n_boot, seed=seed)
            row.update(count_mae=ci["estimate"], count_mae_lo=ci["ci_low"], count_mae_hi=ci["ci_high"], n_count=len(cnt))
        if len(loc):
            ci = bootstrap_micro_f1_ci(loc.tp.to_numpy(), loc.n_pred.to_numpy(), loc.n_ref.to_numpy(), n_boot=n_boot, seed=seed)
            row.update(micro_f1=ci["estimate"], micro_f1_lo=ci["ci_low"], micro_f1_hi=ci["ci_high"])
            h = loc["hallucination_any"].map(lambda v: np.nan if v is None or v != v else float(bool(v) if not isinstance(v, str) else v == "True")).dropna()
            if len(h):
                ci = bootstrap_mean_ci(h.to_numpy(), n_boot=n_boot, seed=seed)
                row.update(halluc=ci["estimate"], halluc_lo=ci["ci_low"], halluc_hi=ci["ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def _arm_axis(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)  # ilk etiket üstte (paylaşılan eksende tekrar ters çevirmez)
    ax.tick_params(axis="y", length=0)


def _dot_ci(ax, labels, est, lo, hi, color=SERIES[0], offset=0.0, label=None, filled=None):
    y = np.arange(len(labels)) + offset
    est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    ok = ~np.isnan(est)
    ax.hlines(y[ok], lo[ok], hi[ok], color=color, linewidth=2, zorder=2)
    filled = np.ones(len(labels), bool) if filled is None else np.asarray(filled, bool)
    for yi, e, f, k in zip(y, est, filled, ok):
        if k:
            ax.plot(e, yi, "o", ms=7, color=color, markerfacecolor=color if f else SURFACE,
                    markeredgewidth=1.8, markeredgecolor=SURFACE if f else color, zorder=3)
    if label:
        ax.plot([], [], "o", color=color, ms=7, label=label)


def fig_main(cis: pd.DataFrame, out: Path) -> Path:
    panels = [("count_mae", "Sayım MAE (düşük iyi)"), ("micro_f1", "Konum mikro F1 (yüksek iyi)"),
              ("halluc", "Halüsinasyon payı (düşük iyi)")]
    panels = [p for p in panels if p[0] in cis]
    labels = list(cis["arm"])
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 0.38 * len(labels) + 1.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, title) in zip(axes, panels):
        _dot_ci(ax, labels, cis[col], cis[f"{col}_lo"], cis[f"{col}_hi"])
        ax.set_title(title, loc="left")
        _arm_axis(ax, labels)
        if col != "count_mae":
            ax.set_xlim(-0.02, 1.02)
    fig.text(0.01, 0.005, "Nokta: tahmin; çizgi: görüntü düzeyi bootstrap %95 GA (birincil analiz).", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


METRIC_LABELS = {"count_abs_error": "Sayım mutlak hatası farkı", "f1": "Konum F1 farkı",
                 "hallucination_any": "Halüsinasyon payı farkı"}


def fig_confirmatory(conf: pd.DataFrame, out: Path) -> Path:
    """Metrik başına ayrı panel (farklı birimler aynı eksende gösterilmez)."""
    groups = [(m, conf[conf.metric == m]) for m in METRIC_LABELS if (conf.metric == m).any()]
    heights = [len(g) + 1.2 for _, g in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(7.2, 0.42 * sum(heights) + 0.6),
                             gridspec_kw={"height_ratios": heights})
    axes = np.atleast_1d(axes)
    for ax, (metric, g) in zip(axes, groups):
        labels = [f"{r.test_id}: {r.arm_a} − {r.arm_b}" for r in g.itertuples()]
        _dot_ci(ax, labels, g.diff_estimate, g.diff_ci_low, g.diff_ci_high, filled=g.reject_h0.astype(bool))
        ax.axvline(0, color=TEXT2, linewidth=1, zorder=1)
        _arm_axis(ax, labels)
        lo, hi = np.nanmin(g.diff_ci_low), np.nanmax(g.diff_ci_high)
        pad = 0.1 * max(hi - lo, 1e-6)
        ax.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
        ax.set_title(METRIC_LABELS[metric] + " (a − b), %95 GA", loc="left")
        for k, r in enumerate(g.itertuples()):
            ax.annotate(f"Holm p = {r.p_holm:.3f}", (1.0, k), xycoords=("axes fraction", "data"), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    fig.text(0.01, 0.005, "Dolu işaret: Holm düzeltmesinden sonra anlamlı (α = 0,05); boş işaret: anlamlı değil.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 0.84, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_subgroups(sub: pd.DataFrame, out: Path) -> Path:
    arms = sorted(sub["arm"].unique(), key=arm_sort_key)
    pairs = [(("small", "Küçük (8–16 px)"), ("large", "Büyük (> 16 px)")),
             (("overlapping", "Örtüşen"), ("isolated", "Yalnız"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.42 * len(arms) + 1.5), sharey=True)
    for ax, pair in zip(axes, pairs):
        for k, (name, lab) in enumerate(pair):
            s = sub[sub.subgroup == name].set_index("arm").reindex(arms)
            n, f = s["n_ref"].to_numpy(float), s["found"].to_numpy(float)
            rec = np.where(n > 0, f / np.where(n > 0, n, 1), np.nan)
            se = np.sqrt(rec * (1 - rec) / np.where(n > 0, n, np.nan))  # Wilson yerine basit; yalnızca betimsel
            _dot_ci(ax, arms, rec, rec - 1.96 * se, rec + 1.96 * se, color=SERIES[k], offset=-0.15 + 0.3 * k, label=lab)
        _arm_axis(ax, arms)
        ax.set_xlim(-0.02, 1.02)
        ax.set_title("Recall: " + " / ".join(p[1].split(" (")[0].lower() for p in pair), loc="left")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=8, handletextpad=0.2)
    fig.text(0.01, 0.005, "Keşfedici (K4). Konum sorusu; krater düzeyinde havuzlanmış recall, çizgi: normal yaklaşım %95 GA.", color=TEXT2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def results_markdown(summary: pd.DataFrame, cis: pd.DataFrame, conf: pd.DataFrame | None) -> str:
    def f(v, d=3):
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

    lines = ["## Birincil analiz özeti", "",
             "| Kol | Sayım MAE [%95 GA] | Konum mikro F1 [%95 GA] | Halüsinasyonlu görüntü payı [%95 GA] | Ayrıştırma hatası |",
             "|---|---|---|---|---|"]
    prim = summary[summary.policy == "empty"]
    for r in cis.itertuples():
        pf = prim[prim.arm == r.arm]["parse_failure_rate"].mean()
        cell = lambda c: f"{f(getattr(r, c, np.nan))} [{f(getattr(r, c + '_lo', np.nan))}, {f(getattr(r, c + '_hi', np.nan))}]"
        lines.append(f"| {r.arm} | {cell('count_mae')} | {cell('micro_f1')} | {cell('halluc')} | {f(pf * 100, 1)} % |")
    if conf is not None and len(conf):
        lines += ["", "## Doğrulayıcı testler", "",
                  "| Test | Karşılaştırma | Metrik | n | Fark [%95 GA] | Etki | p | Holm p | Sonuç |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in conf.itertuples():
            lines.append(f"| {r.test_id} | {r.arm_a} − {r.arm_b} | {r.metric} | {r.n_pairs} | {f(r.diff_estimate)} "
                         f"[{f(r.diff_ci_low)}, {f(r.diff_ci_high)}] | {f(r.effect_size)} | {f(r.p_value, 4)} | "
                         f"{f(r.p_holm, 4)} | {'H0 red' if r.reject_h0 else 'red edilemedi'} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="Sonuç grafikleri ve tablosu (D30)")
    ap.add_argument("--tables", type=Path, default=Path("results/metrics"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    _style()
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.tables / "image_metrics.csv")
    summary = pd.read_csv(args.tables / "summary.csv")
    cis = arm_metric_cis(metrics, n_boot=args.n_boot)
    cis.to_csv(args.tables / "arm_metrics_ci.csv", index=False)
    made = [fig_main(cis, args.out / "fig_main_metrics.png")]
    conf = None
    cpath = args.tables / "confirmatory_tests.csv"
    if cpath.exists() and cpath.stat().st_size > 1:
        conf = pd.read_csv(cpath)
        if len(conf):
            made.append(fig_confirmatory(conf, args.out / "fig_confirmatory.png"))
    spath = args.tables / "subgroups.csv"
    if spath.exists() and spath.stat().st_size > 1:
        sub = pd.read_csv(spath)
        if len(sub):
            made.append(fig_subgroups(sub, args.out / "fig_subgroups.png"))
    (args.tables / "results_table.md").write_text(results_markdown(summary, cis, conf), encoding="utf-8")
    print("\n".join(str(p) for p in made + [args.tables / "results_table.md"]))


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
