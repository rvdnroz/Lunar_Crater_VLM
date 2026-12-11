"""Uçtan uca değerlendirme (D18–D30): model JSONL kayıtları + referans -> tablolar.

Girdiler
--------
* ``--records``: Öğrenci 3'ün JSONL dosyaları. Her satır en az şunları içerir:
  ``run_id, image_id, question_type, condition, geometry_source,
  parsed_response, parse_status`` (isteğe bağlı ``attempt``). Aynı
  ``run_id + image_id + question_type`` için en yüksek ``attempt`` kullanılır.
* ``--reference``: ``data/annotations/annotations.json`` (oracle geometri de budur).
* ``--geometry hough=... corrupted=...``: modele verilen aday geometri kayıtları
  (ortak şema). Kopyalama oranı ve K1 için gerekir.

Soru türleri (``question_type``): ``count``/``sayim``, ``location``/``konum``,
``size``/``boyut``, ``morphology``/``morfoloji`` (morfoloji hakem rubriğiyle
ayrıca değerlendirilir, burada atlanır).

Çıktılar (``--out``):
* ``image_metrics.csv``: görüntü × kol × soru × ayrıştırma politikası.
* ``summary.csv``: kol × soru × politika özetleri.
* ``confirmatory_tests.csv``: 9 doğrulayıcı test (birincil politika), Holm, bootstrap GA.
* ``subgroups.csv``: küçük/büyük, örtüşen/yalnız krater recall'u (konum sorusu).
* ``run_info.json``: girdi dosyaları ve SHA-256 özetleri.

Kullanım::

    python -m src.evaluation.run_evaluation --records results/predictions/*.jsonl \\
        --reference data/annotations/annotations.json \\
        --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json \\
        --out results/metrics
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from src.dataset.annotation_utils import craters_to_pixels, load_records
from src.evaluation.metrics import (
    SIZE_REF_TOP_K,
    evaluate_image,
    largest_k,
    subgroup_recall_counts,
    summarize,
)
from src.evaluation.statistical_analysis import CONFIRMATORY_TESTS, make_arm, run_confirmatory_tests

QUESTION_ALIASES = {
    "count": "count", "sayim": "count", "sayım": "count",
    "location": "location", "konum": "location",
    "size": "size", "boyut": "size",
    "morphology": "morphology", "morfoloji": "morphology",
}
OK_STATUSES = {"ok", "success", "parsed"}


# ---------------------------------------------------------------------------
# Okuma
# ---------------------------------------------------------------------------

def read_jsonl(paths: Iterable[Path]) -> pd.DataFrame:
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{ln} geçersiz JSON: {e}") from e
    df = pd.DataFrame(rows)
    need = {"run_id", "image_id", "question_type", "condition", "parsed_response", "parse_status"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"JSONL alanları eksik: {sorted(missing)}")
    if "geometry_source" not in df:
        df["geometry_source"] = None
    df["attempt"] = pd.to_numeric(df["attempt"], errors="coerce").fillna(1) if "attempt" in df else 1
    df["question_type"] = df["question_type"].map(lambda q: QUESTION_ALIASES.get(str(q).lower(), str(q).lower()))
    df = df.sort_values("attempt", kind="stable").drop_duplicates(["run_id", "image_id", "question_type"], keep="last")
    df["arm"] = [make_arm(c, g) for c, g in zip(df["condition"], df["geometry_source"])]
    return df.reset_index(drop=True)


def _craters_px(parsed: Any, width: int, height: int) -> np.ndarray:
    """Model yanıtındaki normalize kraterleri piksel dizisine çevirir.

    Tüm kraterlerde ``r`` varsa (N,3), yoksa (N,2). Bozuk girdi ValueError verir.
    """
    if not isinstance(parsed, Mapping) or not isinstance(parsed.get("craters"), list):
        raise ValueError("'craters' listesi yok")
    items = parsed["craters"]
    has_r = bool(items) and all(isinstance(c, Mapping) and c.get("r") is not None for c in items)
    out = []
    for c in items:
        x, y = float(c["x"]) * width, float(c["y"]) * height
        out.append((x, y, float(c["r"]) * width) if has_r else (x, y))
    if not out:
        return np.zeros((0, 3))
    arr = np.asarray(out, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("sonlu olmayan koordinat")
    return arr


def _count(parsed: Any) -> float:
    if not isinstance(parsed, Mapping):
        raise ValueError("sayım yanıtı sözlük değil")
    for key in ("sayi", "sayı", "count", "crater_count"):
        if key in parsed and parsed[key] is not None:
            v = float(parsed[key])
            if not np.isfinite(v) or v < 0:
                raise ValueError("geçersiz sayı")
            return v
    raise ValueError("sayım alanı yok")


# Sayım sorusunda konum eşleşmesi yoktur; bu alanlar tanımsız (NaN) kalmalıdır.
_MATCH_ONLY_FIELDS = ("tp", "fp", "fn", "precision", "recall", "f1", "n_pred", "n_hallucinated",
                      "hallucination_rate", "mean_iou", "radius_rel_error_mean", "copy_rate")


def _count_only(res: dict[str, Any]) -> dict[str, Any]:
    """Sayım satırından eşleşmeye dayalı metrikleri siler (VLM ve K1 için ortak)."""
    res = dict(res)
    for k in _MATCH_ONLY_FIELDS:
        res[k] = np.nan
    res["hallucination_any"] = None
    return res


# ---------------------------------------------------------------------------
# Görüntü düzeyi değerlendirme
# ---------------------------------------------------------------------------

def evaluate_records(
    df: pd.DataFrame,
    reference: Mapping[str, Mapping[str, Any]],
    geometry: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    policies: tuple[str, ...] = ("empty", "exclude"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(görüntü metrikleri, alt grup sayıları) döndürür."""
    geometry = dict(geometry or {})
    geometry.setdefault("oracle", reference)
    rows, sub_rows = [], []
    for rec in df.itertuples(index=False):
        q = rec.question_type
        if q == "morphology":
            continue
        ref_rec = reference.get(rec.image_id)
        if ref_rec is None:
            raise KeyError(f"Referansta olmayan görüntü: {rec.image_id}")
        w, h = ref_rec["width"], ref_rec["height"]
        ref = craters_to_pixels(ref_rec)
        ok = str(rec.parse_status).lower() in OK_STATUSES
        pred, count, note = None, None, ""
        if ok:
            try:
                if q == "count":
                    count = _count(rec.parsed_response)
                else:
                    pred = _craters_px(rec.parsed_response, w, h)
            except (ValueError, KeyError, TypeError) as e:
                ok, note = False, f"şema hatası: {e}"
        evidence = None
        gs = rec.geometry_source if isinstance(rec.geometry_source, str) else None
        if gs and q != "count" and gs in geometry and rec.image_id in geometry[gs]:
            evidence = craters_to_pixels(geometry[gs][rec.image_id])
        base = {"run_id": rec.run_id, "image_id": rec.image_id, "question_type": q,
                "condition": rec.condition, "geometry_source": gs, "arm": rec.arm, "note": note}
        for pol in policies:
            if q == "count":
                res = _count_only(evaluate_image(ref, None, pred_count=count, parse_failed=not ok,
                                                 parse_failure_policy=pol))
            else:
                res = evaluate_image(ref, pred, parse_failed=not ok, parse_failure_policy=pol,
                                     evidence_px=evidence, ref_top_k=SIZE_REF_TOP_K if q == "size" else None)
            rows.append({**base, "policy": pol, **res})
        if q == "location":
            method = "iou" if (pred is not None and pred.ndim == 2 and pred.shape[1] == 3) else "center"
            sub_rows.append({"arm": rec.arm, "image_id": rec.image_id,
                             **subgroup_recall_counts(ref, pred if ok else None, method)})
    return pd.DataFrame(rows), pd.DataFrame(sub_rows)


def evaluate_k1(reference: Mapping[str, Mapping[str, Any]], hough: Mapping[str, Mapping[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """K1: Sayım ve konum için tüm adayları, boyut için en büyük üç adayı karşılaştırır."""
    rows, sub_rows = [], []
    for image_id, ref_rec in reference.items():
        h = hough.get(image_id)
        if h is None:
            continue
        ref, pred = craters_to_pixels(ref_rec), craters_to_pixels(h)
        base = {"run_id": "K1", "image_id": image_id, "condition": "K1", "geometry_source": "hough",
                "arm": "K1-hough", "note": "", "policy": "empty"}
        res_loc = evaluate_image(ref, pred)
        rows.append({**base, "question_type": "location", **res_loc})
        res_cnt = _count_only(evaluate_image(ref, None, pred_count=float(len(pred))))
        rows.append({**base, "question_type": "count", **res_cnt})
        size_pred = largest_k(pred, SIZE_REF_TOP_K)
        rows.append({**base, "question_type": "size", **evaluate_image(ref, size_pred, ref_top_k=SIZE_REF_TOP_K)})
        sub_rows.append({"arm": "K1-hough", "image_id": image_id, **subgroup_recall_counts(ref, pred)})
    return pd.DataFrame(rows), pd.DataFrame(sub_rows)


# ---------------------------------------------------------------------------
# Özetler ve testler
# ---------------------------------------------------------------------------

def summary_table(metrics: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (arm, q, pol), g in metrics.groupby(["arm", "question_type", "policy"], sort=True):
        out.append({"arm": arm, "question_type": q, "policy": pol, **summarize(g)})
    return pd.DataFrame(out)


def confirmatory_table(metrics: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    """Birincil politika: sayım hatası (count sorusu), F1 ve halüsinasyon (location sorusu)."""
    prim = metrics[metrics["policy"] == "empty"]
    cnt = prim[prim.question_type == "count"][["arm", "image_id", "count_abs_error"]]
    loc = prim[prim.question_type == "location"][["arm", "image_id", "f1", "hallucination_any"]]
    wide = cnt.merge(loc, on=["arm", "image_id"], how="outer")
    arms = set(wide["arm"])
    tests = [t for t in CONFIRMATORY_TESTS if {t.arm_a, t.arm_b} <= arms]
    if not tests:
        return pd.DataFrame()
    wide["hallucination_any"] = wide["hallucination_any"].map(lambda v: np.nan if v is None or v != v else bool(v))
    res = run_confirmatory_tests(wide, tests=tests, **kw)
    skipped = [t.test_id for t in CONFIRMATORY_TESTS if t not in tests]
    res.attrs["skipped"] = skipped
    return res


def subgroup_table(sub: pd.DataFrame) -> pd.DataFrame:
    if sub.empty:
        return sub
    g = sub.groupby("arm").sum(numeric_only=True)
    out = []
    for arm, r in g.iterrows():
        for name in ("small", "large", "overlapping", "isolated"):
            n, tp = r[f"n_{name}"], r[f"tp_{name}"]
            out.append({"arm": arm, "subgroup": name, "n_ref": int(n), "found": int(tp),
                        "recall": tp / n if n else np.nan})
    return pd.DataFrame(out)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="LLaVA-LE krater değerlendirmesi")
    ap.add_argument("--records", nargs="*", default=[], help="JSONL dosyaları (glob olabilir)")
    ap.add_argument("--reference", type=Path, default=Path("data/annotations/annotations.json"))
    ap.add_argument("--geometry", nargs="*", default=[], help="kaynak=yol (hough=..., corrupted=...)")
    ap.add_argument("--out", type=Path, default=Path("results/metrics"))
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    reference = load_records(args.reference)
    geometry = {}
    for item in args.geometry:
        src, _, path = item.partition("=")
        geometry[src] = load_records(Path(path))
    paths = [Path(p) for pat in args.records for p in sorted(glob.glob(pat))]

    parts, subs = [], []
    if paths:
        m, s = evaluate_records(read_jsonl(paths), reference, geometry)
        parts.append(m), subs.append(s)
    if "hough" in geometry:
        m, s = evaluate_k1(reference, geometry["hough"])
        parts.append(m), subs.append(s)
    if not parts:
        sys.exit("Değerlendirilecek kayıt yok (--records ya da --geometry hough=... verin).")
    metrics = pd.concat(parts, ignore_index=True)
    sub = pd.concat(subs, ignore_index=True)

    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / "image_metrics.csv", index=False)
    summary = summary_table(metrics)
    summary.to_csv(args.out / "summary.csv", index=False)
    conf = confirmatory_table(metrics, n_boot=args.n_boot)
    conf.to_csv(args.out / "confirmatory_tests.csv", index=False)
    subgroup_table(sub).to_csv(args.out / "subgroups.csv", index=False)
    info = {"reference": str(args.reference), "reference_sha256": _sha256(args.reference),
            "records": {str(p): _sha256(p) for p in paths},
            "geometry": {k: v for k, v in (i.split("=", 1) for i in args.geometry)},
            "skipped_tests": conf.attrs.get("skipped", [t.test_id for t in CONFIRMATORY_TESTS])}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    pd.set_option("display.width", 200)
    cols = ["arm", "question_type", "n_images", "n_parse_failed", "count_mae", "micro_f1", "hallucination_any_share", "copy_rate_mean"]
    print(summary[summary.policy == "empty"][cols].round(3).to_string(index=False))
    if len(conf):
        print("\nDoğrulayıcı testler:")
        print(conf[["test_id", "arm_a", "arm_b", "metric", "n_pairs", "p_value", "p_holm", "reject_h0", "diff_estimate"]].round(4).to_string(index=False))
    if info["skipped_tests"]:
        print(f"\nAtlanan testler (kol eksik): {', '.join(info['skipped_tests'])}")
    print(f"\nTablolar -> {args.out}")


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
