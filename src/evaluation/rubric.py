"""Morfoloji yanıtlarının hakem rubriğiyle değerlendirilmesi (D29).

Ayrıntılar ve puan tanımları: ``docs/MORPHOLOGY_RUBRIC.md``.

Akış:

1. ``prepare``: Model JSONL kayıtlarındaki morfoloji yanıtlarından körleştirilmiş
   hakem istekleri (``judge_requests.jsonl``) ve ayrı bir anahtar dosyası
   (``judge_key.csv``) üretir. Hakem koşul adını, run_id'yi ve model adını görmez.
2. Hakem (Öğrenci 3'ün çalıştırdığı model ya da insan) her istek için
   ``{"request_id": ..., "response": "<hakem metni>"}`` satırları yazar.
3. ``summarize``: Hakem yanıtlarını ayrıştırır, anahtarla birleştirir, kol başına
   boyut ortalamalarını bootstrap GA ile verir. İsteğe bağlı insan kalibrasyonu
   için ağırlıklı kappa hesaplar.

Kullanım::

    python -m src.evaluation.rubric prepare --records "results/predictions/*.jsonl" \\
        --reference data/annotations/annotations.json \\
        --geometry hough=results/geometry/hough.json corrupted=results/geometry/corrupted.json \\
        --out results/metrics/judge
    python -m src.evaluation.rubric summarize --judge results/metrics/judge/judge_responses.jsonl \\
        --key results/metrics/judge/judge_key.csv --out results/metrics [--human results/metrics/judge/human_scores.csv]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.dataset.annotation_utils import craters_to_pixels, load_records
from src.evaluation.statistical_analysis import DEFAULT_SEED, bootstrap_mean_ci

RUBRIC_VERSION = "1.0"
DIMENSIONS = ("gorsel_dogruluk", "kanit_tutarliligi", "uydurmadan_kacinma")
DIMENSION_LABELS = {
    "gorsel_dogruluk": "Görsel doğruluk",
    "kanit_tutarliligi": "Kanıtla tutarlılık",
    "uydurmadan_kacinma": "Uydurmadan kaçınma",
}
EVIDENCE_TOP_K = 15  # hakeme gösterilen en büyük aday sayısı
CALIBRATION_N = 30

JUDGE_PROMPT = """Sen Ay yüzeyi görüntülerini değerlendiren bir hakemsin. Aşağıda 224×224 piksellik bir Ay görüntüsü, \
bu görüntüdeki kraterlerin referans özeti ve bir modelin görüntü için yazdığı morfolojik açıklama var. \
Açıklamayı yalnızca aşağıdaki üç boyutta, her biri 0, 1 ya da 2 puanla değerlendir.

1. gorsel_dogruluk: Açıklama görüntüdekiyle ve referans özetiyle uyumlu mu?
   2 = belirtilen özelliklerin (krater sayısı/yoğunluğu, büyük kraterlerin konumu, kenar keskinliği, örtüşme, \
merkezi tepe vb.) tamamı ya da neredeyse tamamı doğru.
   1 = doğru ve yanlış ifadeler karışık ya da açıklama doğru ama çok genel.
   0 = ana ifadeler görüntüyle çelişiyor.
2. kanit_tutarliligi: Açıklama modele verilen geometrik kanıtla çelişiyor mu?
   2 = kanıtla çelişki yok. 1 = küçük bir çelişki var (ör. sayı ya da boyut biraz farklı). \
0 = açık çelişki var (ör. kanıt 15 krater verirken "tek krater" demek).
   MODELE KANIT VERİLMEDİYSE bu alanı null yaz.
3. uydurmadan_kacinma: Açıklama görüntüden çıkarılamayacak iddialarda bulunuyor mu?
   2 = yalnızca görülebilen şeyleri söylüyor. 1 = bir ölçüde abartı ya da doğrulanamayan tek bir ayrıntı var. \
0 = görüntüde olmayan yapılar (lav akıntısı, iniş aracı, su izi vb.), kesin yaş ya da isim gibi \
doğrulanamayan iddialar içeriyor.

Kurallar: Açıklamanın uzunluğu ya da dili puanı etkilemez. Belirsiz durumda düşük puanı seç. \
Yalnızca aşağıdaki JSON nesnesini döndür, başka metin yazma:
{{"gorsel_dogruluk": 0-2, "kanit_tutarliligi": 0-2 ya da null, "uydurmadan_kacinma": 0-2, "gerekce": "en fazla iki cümle"}}

Görüntü: {image_id}
Referans özeti: {reference_summary}
Modele verilen geometrik kanıt: {evidence}
Modelin açıklaması:
\"\"\"{answer}\"\"\"
"""


# ---------------------------------------------------------------------------
# İstek hazırlama
# ---------------------------------------------------------------------------

def _circle_list(record: Mapping[str, Any], top_k: int) -> tuple[int, str]:
    px = craters_to_pixels(record)
    if len(px) == 0:
        return 0, "yok"
    order = np.argsort(-px[:, 2])[:top_k]
    items = ", ".join(f"(x={px[i, 0]:.0f}, y={px[i, 1]:.0f}, çap={2 * px[i, 2]:.0f} px)" for i in order)
    return len(px), items


def reference_summary(record: Mapping[str, Any]) -> str:
    n, items = _circle_list(record, 3)
    if n == 0:
        return "Referansta 8 px'ten büyük krater yok."
    return f"Referansta {n} krater (çap ≥ 8 px) var. En büyükleri: {items}. Koordinatlar piksel, sol üst köşe (0, 0)."


def evidence_summary(record: Mapping[str, Any] | None) -> str | None:
    if record is None:
        return None
    n, items = _circle_list(record, EVIDENCE_TOP_K)
    more = f" (en büyük {EVIDENCE_TOP_K} tanesi gösteriliyor)" if n > EVIDENCE_TOP_K else ""
    return f"{n} aday krater{more}: {items}."


def answer_text(row: Mapping[str, Any]) -> str:
    """Morfoloji yanıtını metne çevirir; boşsa ''."""
    if str(row.get("parse_status")) == "ok":
        p = row.get("parsed_response")
        if isinstance(p, str):
            return p.strip()
        if isinstance(p, Mapping):
            for k in ("text", "metin", "aciklama", "açıklama", "description"):
                if isinstance(p.get(k), str):
                    return p[k].strip()
    raw = row.get("raw_response")
    return raw.strip() if isinstance(raw, str) else ""


def build_requests(df: pd.DataFrame, reference: Mapping[str, Any], geometry: Mapping[str, Mapping[str, Any]],
                   seed: int = DEFAULT_SEED) -> tuple[list[dict], pd.DataFrame]:
    """Morfoloji satırlarından körleştirilmiş istekler ve anahtar tablosu üretir.

    Boş yanıtlar hakeme gönderilmez; anahtarda ``judged=False`` olarak kalır.
    İstek sırası karıştırılır, kimlikler sıradan bağımsızdır (``M0001`` ...).
    """
    m = df[df.question_type == "morphology"].reset_index(drop=True)
    perm = np.random.default_rng(seed).permutation(len(m))
    requests, key = [], []
    for n, i in enumerate(perm, 1):
        row = m.iloc[i]
        rid = f"M{n:04d}"
        gs = row.get("geometry_source")
        gs = None if gs is None or (isinstance(gs, float) and np.isnan(gs)) or gs in ("", "none") else gs
        if gs is None:
            ev_rec = None
        elif gs == "oracle":
            ev_rec = reference.get(row.image_id)
        else:
            ev_rec = geometry.get(gs, {}).get(row.image_id)
            if ev_rec is None:
                raise KeyError(f"{row.image_id}: '{gs}' geometrisi bulunamadı")
        text = answer_text(row)
        key.append({"request_id": rid, "run_id": row.run_id, "image_id": row.image_id, "arm": row.arm,
                    "condition": row.condition, "geometry_source": gs, "has_evidence": ev_rec is not None,
                    "judged": bool(text)})
        if not text:
            continue
        ev = evidence_summary(ev_rec)
        prompt = JUDGE_PROMPT.format(image_id=row.image_id, reference_summary=reference_summary(reference[row.image_id]),
                                     evidence=ev if ev else "Modele geometrik kanıt verilmedi.", answer=text)
        requests.append({"request_id": rid, "image_id": row.image_id, "has_evidence": ev_rec is not None,
                         "rubric_version": RUBRIC_VERSION, "prompt": prompt})
    return requests, pd.DataFrame(key)


def calibration_sample(key: pd.DataFrame, n: int = CALIBRATION_N, seed: int = DEFAULT_SEED) -> list[str]:
    """İnsan kalibrasyonu için kollara dengeli dağılmış ``n`` istek kimliği."""
    k = key[key.judged].sort_values("request_id")
    if k.empty:
        return []
    rng = np.random.default_rng(seed)
    arms = sorted(k.arm.unique())
    per = int(np.ceil(n / len(arms)))
    ids = []
    for a in arms:
        pool = k[k.arm == a].request_id.to_numpy()
        ids += list(rng.choice(pool, min(per, len(pool)), replace=False))
    rng.shuffle(ids)
    return sorted(ids[:n])


# ---------------------------------------------------------------------------
# Hakem yanıtlarını ayrıştırma ve özetleme
# ---------------------------------------------------------------------------

def parse_judge_response(text: str, has_evidence: bool) -> dict[str, Any]:
    """Hakem metnindeki JSON'u doğrular. Geçersizse ValueError."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("JSON nesnesi yok")
    obj = json.loads(m.group(0))
    out = {}
    for d in DIMENSIONS:
        v = obj.get(d)
        if d == "kanit_tutarliligi" and not has_evidence:
            out[d] = np.nan  # kanıt yoksa bu boyut tanımsız; hakemin yazdığı değer yok sayılır
            continue
        if isinstance(v, bool) or v not in (0, 1, 2):
            raise ValueError(f"{d}: 0, 1 ya da 2 olmalı, {v!r} geldi")
        out[d] = float(v)
    out["gerekce"] = str(obj.get("gerekce", ""))
    return out


def read_judge(path: str | Path, key: pd.DataFrame) -> pd.DataFrame:
    """Hakem JSONL'ini anahtarla birleştirir. Son satır geçerlidir (yeniden deneme)."""
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    latest = {r["request_id"]: r for r in rows}
    ev = dict(zip(key.request_id, key.has_evidence))
    parsed = []
    for rid, r in latest.items():
        if rid not in ev:
            raise KeyError(f"{rid}: anahtar dosyasında yok")
        try:
            rec = {"request_id": rid, "judge_ok": True, **parse_judge_response(r.get("response", ""), ev[rid])}
        except (ValueError, json.JSONDecodeError) as e:
            rec = {"request_id": rid, "judge_ok": False, "judge_error": str(e)}
        parsed.append(rec)
    out = key.merge(pd.DataFrame(parsed, columns=["request_id", "judge_ok", *DIMENSIONS, "gerekce", "judge_error"]),
                    on="request_id", how="left")
    out["judge_ok"] = out["judge_ok"].astype("boolean").fillna(False).astype(bool)
    out["mean_score"] = out[list(DIMENSIONS)].mean(axis=1, skipna=True)
    return out


def summarize_scores(scores: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Kol × boyut ortalamaları ve bootstrap %95 GA (keşfedici; test yok)."""
    rows = []
    for arm, g in scores.groupby("arm", sort=True):
        ok = g[g.judge_ok]
        base = {"arm": arm, "n_answers": len(g), "n_empty": int((~g.judged).sum()),
                "n_judge_failed": int((g.judged & ~g.judge_ok).sum())}
        for d in (*DIMENSIONS, "mean_score"):
            ci = bootstrap_mean_ci(ok[d].to_numpy(float), n_boot=n_boot)
            rows.append({**base, "dimension": d, "n_scored": int(ok[d].notna().sum()),
                         "mean": ci["estimate"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
    return pd.DataFrame(rows)


def weighted_kappa(a, b, categories=(0, 1, 2)) -> float:
    """Karesel ağırlıklı Cohen kappa (sıralı 0–2 puanlar)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep].astype(int), b[keep].astype(int)
    if len(a) == 0:
        return np.nan
    k = len(categories)
    idx = {c: i for i, c in enumerate(categories)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    denom = (w * exp).sum()
    return 1.0 if denom == 0 else float(1 - (w * obs).sum() / denom)


def calibration_table(scores: pd.DataFrame, human: pd.DataFrame) -> pd.DataFrame:
    """İnsan ve hakem puanlarının uyumu: boyut başına kesin uyum ve ağırlıklı kappa."""
    m = scores.merge(human, on="request_id", suffixes=("", "_human"))
    rows = []
    for d in DIMENSIONS:
        a, b = m[d].to_numpy(float), m[f"{d}_human"].to_numpy(float)
        keep = ~(np.isnan(a) | np.isnan(b))
        rows.append({"dimension": d, "n": int(keep.sum()),
                     "exact_agreement": float((a[keep] == b[keep]).mean()) if keep.any() else np.nan,
                     "weighted_kappa": weighted_kappa(a, b)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _prepare(args) -> None:  # pragma: no cover - CLI
    from src.evaluation.run_evaluation import read_jsonl
    import glob

    paths = sorted({p for pat in args.records for p in glob.glob(pat)})
    if not paths:
        sys.exit("JSONL dosyası bulunamadı")
    df = read_jsonl(paths)
    reference = load_records(args.reference)
    geometry = {}
    for item in args.geometry or []:
        name, path = item.split("=", 1)
        geometry[name] = load_records(path)
    requests, key = build_requests(df, reference, geometry)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "judge_requests.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in requests),
                                                    encoding="utf-8")
    key.to_csv(args.out / "judge_key.csv", index=False)
    cal = calibration_sample(key)
    pd.DataFrame({"request_id": cal, **{d: "" for d in DIMENSIONS}}).to_csv(args.out / "human_scores_template.csv",
                                                                            index=False)
    print(f"{len(requests)} istek ({int((~key.judged).sum())} boş yanıt gönderilmedi) -> {args.out}")
    print(f"İnsan kalibrasyonu: {len(cal)} istek -> human_scores_template.csv")


def _summarize(args) -> None:  # pragma: no cover - CLI
    key = pd.read_csv(args.key)
    key["geometry_source"] = key["geometry_source"].where(key["geometry_source"].notna(), None)
    scores = read_judge(args.judge, key)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "morphology_scores.csv", index=False)
    summ = summarize_scores(scores)
    summ.to_csv(args.out / "morphology_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ[summ.dimension == "mean_score"].round(3).to_string(index=False))
    if args.human:
        cal = calibration_table(scores, pd.read_csv(args.human))
        cal.to_csv(args.out / "morphology_calibration.csv", index=False)
        print("\nİnsan–hakem uyumu:\n" + cal.round(3).to_string(index=False))


def main(argv=None) -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description="Morfoloji hakem rubriği (D29)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--reference", type=Path, default=Path("data/annotations/annotations.json"))
    p.add_argument("--geometry", nargs="*")
    p.add_argument("--out", type=Path, default=Path("results/metrics/judge"))
    s = sub.add_parser("summarize")
    s.add_argument("--judge", type=Path, required=True)
    s.add_argument("--key", type=Path, default=Path("results/metrics/judge/judge_key.csv"))
    s.add_argument("--human", type=Path)
    s.add_argument("--out", type=Path, default=Path("results/metrics"))
    args = ap.parse_args(argv)
    _prepare(args) if args.cmd == "prepare" else _summarize(args)


if __name__ == "__main__":  # pragma: no cover
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
