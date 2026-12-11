import json

import numpy as np
import pandas as pd
import pytest

from src.dataset.annotation_utils import build_geometry_record
from src.evaluation.metrics import crater_subgroups, subgroup_recall_counts
from src.evaluation.run_evaluation import (
    confirmatory_table,
    evaluate_k1,
    evaluate_records,
    read_jsonl,
    subgroup_table,
    summary_table,
)

ARMS = [("B0", None), ("B2", "hough"), ("B3", "hough"), ("B3", "oracle"), ("B3", "corrupted")]


def _reference(n=12, seed=0):
    rng = np.random.default_rng(seed)
    refs = {}
    for i in range(n):
        k = int(rng.integers(3, 8))
        circles = [(float(rng.uniform(30, 190)), float(rng.uniform(30, 190)), float(rng.uniform(5, 20))) for _ in range(k)]
        refs[f"img{i:02d}"] = build_geometry_record(f"img{i:02d}", 224, 224, circles, "oracle")
    return refs


def _jsonl(path, refs, seed=1):
    rng = np.random.default_rng(seed)
    lines = []
    for cond, gs in ARMS:
        skill = {"B0": 0.3, "B2": 0.6, "B3": 0.7}[cond] + (0.2 if gs == "oracle" else 0) - (0.3 if gs == "corrupted" else 0)
        for iid, rec in refs.items():
            cr = rec["craters"]
            keep = [c for c in cr if rng.uniform() < skill]
            fake = [{"x": float(rng.uniform(0.1, 0.9)), "y": float(rng.uniform(0.1, 0.9)), "r": 0.03} for _ in range(int(rng.integers(0, 3)))]
            loc = [{"x": c["x"], "y": c["y"], "r": c["r"]} for c in keep] + fake
            base = {"run_id": f"{cond}-{gs}", "image_id": iid, "condition": cond, "geometry_source": gs}
            lines.append({**base, "question_type": "sayim", "parsed_response": {"sayi": len(loc)}, "parse_status": "ok"})
            lines.append({**base, "question_type": "konum", "parsed_response": {"craters": loc}, "parse_status": "ok"})
            lines.append({**base, "question_type": "boyut", "parsed_response": {"craters": loc[:3]}, "parse_status": "ok"})
            lines.append({**base, "question_type": "morfoloji", "parsed_response": {"text": "x"}, "parse_status": "ok"})
    # ayrıştırma hatası, şema hatası ve yeniden deneme
    lines.append({"run_id": "B0-None", "image_id": "img00", "condition": "B0", "geometry_source": None,
                  "question_type": "konum", "parsed_response": None, "parse_status": "failed", "attempt": 2})
    lines.append({"run_id": "B0-None", "image_id": "img01", "condition": "B0", "geometry_source": None,
                  "question_type": "sayim", "parsed_response": {"yanlis": 1}, "parse_status": "ok", "attempt": 2})
    path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    return path


def test_end_to_end(tmp_path):
    refs = _reference()
    df = read_jsonl([_jsonl(tmp_path / "r.jsonl", refs)])
    assert set(df.question_type) == {"count", "location", "size", "morphology"}
    assert df.duplicated(["run_id", "image_id", "question_type"]).sum() == 0
    hough = {k: build_geometry_record(k, 224, 224, [(c["x"] * 224, c["y"] * 224, c["r"] * 224) for c in v["craters"][:2]], "hough")
             for k, v in refs.items()}
    m, sub = evaluate_records(df, refs, {"hough": hough})
    assert set(m.policy) == {"empty", "exclude"} and "morphology" not in set(m.question_type)

    b0 = m[(m.arm == "B0") & (m.policy == "empty")].set_index(["image_id", "question_type"])
    assert b0.loc[("img00", "location"), "parse_failed"] and b0.loc[("img00", "location"), "tp"] == 0
    assert b0.loc[("img01", "count"), "count_abs_error"] == refs["img01"]["crater_count"]  # şema hatası -> sıfır
    excl = m[(m.arm == "B0") & (m.policy == "exclude")].set_index(["image_id", "question_type"])
    assert not excl.loc[("img00", "location"), "included"]

    size = m[(m.question_type == "size") & (m.policy == "empty")]
    assert (size.n_ref <= 3).all()
    b2 = m[(m.arm == "B2-hough") & (m.question_type == "location") & (m.policy == "empty")]
    assert b2.copy_rate.notna().all()

    k1, k1_sub = evaluate_k1(refs, hough)
    s = summary_table(m)
    assert {"count_mae", "micro_f1"} <= set(s.columns)
    assert (k1[k1.question_type == "location"].recall <= 1).all()
    # Sayım satırlarında P/R/F1 ve halüsinasyon tanımsız (VLM kolları ve K1).
    s_all = summary_table(pd.concat([m, k1], ignore_index=True))
    cnt = s_all[s_all.question_type == "count"]
    assert {"B0", "K1-hough"} <= set(cnt.arm)
    cols = ["micro_precision", "micro_recall", "micro_f1", "macro_f1", "hallucination_any_share"]
    assert cnt[cols].isna().all().all(), cnt[["arm"] + cols]
    assert cnt.count_mae.notna().all()
    assert k1[k1.question_type == "count"][["tp", "fp", "fn", "f1"]].isna().all().all()
    loc = s_all[s_all.question_type == "location"]
    assert loc.micro_f1.between(0, 1).all()

    conf = confirmatory_table(m, n_boot=50)
    assert len(conf) == 9 and conf.p_holm.between(0, 1).all()
    st = subgroup_table(sub)
    assert set(st.subgroup) == {"small", "large", "overlapping", "isolated"}


def test_confirmatory_skips_missing_arms(tmp_path):
    refs = _reference(6)
    df = read_jsonl([_jsonl(tmp_path / "r.jsonl", refs)])
    m, _ = evaluate_records(df[df.condition != "B3"], refs)
    conf = confirmatory_table(m, n_boot=20)
    assert set(conf.test_id) == {"H1a", "H1b", "H2a"}
    assert set(conf.attrs["skipped"]) == {"H1c", "H1d", "H2b", "H3a", "H3b", "H3c"}


def test_read_jsonl_requires_fields(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"image_id": "a"}))
    with pytest.raises(ValueError):
        read_jsonl([p])


def test_subgroups():
    ref = np.array([[50, 50, 5], [58, 50, 5], [150, 150, 20]], float)  # ilk ikisi kesişiyor, küçük (çap 10)
    g = crater_subgroups(ref)
    assert g["small"].tolist() == [True, True, False]
    assert g["overlapping"].tolist() == [True, True, False]
    c = subgroup_recall_counts(ref, np.array([[50, 50, 5], [150, 150, 20]], float))
    assert (c["n_small"], c["tp_small"], c["tp_large"], c["tp_overlapping"]) == (2, 1, 1, 1)
    c2 = subgroup_recall_counts(ref, np.array([[50, 50]], float))  # yarıçapsız -> merkez eşleşmesi
    assert c2["tp_small"] == 1


def test_report_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from src.evaluation import report_figures as rf

    refs = _reference(10)
    df = read_jsonl([_jsonl(tmp_path / "r.jsonl", refs)])
    m, sub = evaluate_records(df, refs)
    cis = rf.arm_metric_cis(m, n_boot=20)
    assert list(cis.arm) == ["B0", "B2-hough", "B3-oracle", "B3-hough", "B3-corrupted"]
    assert (cis.micro_f1_lo <= cis.micro_f1).all()
    rf._style()
    conf = confirmatory_table(m, n_boot=20)
    for p in (rf.fig_main(cis, tmp_path / "a.png"), rf.fig_confirmatory(conf, tmp_path / "b.png"),
              rf.fig_subgroups(subgroup_table(sub), tmp_path / "c.png")):
        assert p.stat().st_size > 1000
    md = rf.results_markdown(summary_table(m), cis, conf)
    assert "H3c" in md and "| B0 |" in md


def test_morphology_rubric(tmp_path):
    import pandas as pd

    from src.evaluation import rubric

    refs = _reference(6)
    df = read_jsonl([_jsonl(tmp_path / "r.jsonl", refs)])
    df.loc[(df.question_type == "morphology") & (df.image_id == "img00") & (df.arm == "B0"), "parsed_response"] = None
    df.loc[(df.question_type == "morphology") & (df.image_id == "img00") & (df.arm == "B0"), "parse_status"] = "failed"
    hough = {k: build_geometry_record(k, 224, 224, [(50, 50, 10)], "hough") for k in refs}
    geo = {"hough": hough, "corrupted": hough}
    req, key = rubric.build_requests(df, refs, geo)
    assert len(key) == 6 * 5 and len(req) == len(key) - 1  # boş yanıt gönderilmez
    assert all("B0" not in r["prompt"] and "hough" not in r["prompt"] for r in req)  # körleştirme
    no_ev = key[key.arm == "B0"].request_id
    assert not any(r["has_evidence"] for r in req if r["request_id"] in set(no_ev))

    lines = []
    for r in req:
        if r["request_id"] == req[0]["request_id"]:
            lines.append({"request_id": r["request_id"], "response": "bozuk"})
        ev = "1" if r["has_evidence"] else "null"
        lines.append({"request_id": r["request_id"],
                      "response": f'Yanıt: {{"gorsel_dogruluk": 2, "kanit_tutarliligi": {ev}, "uydurmadan_kacinma": 1, "gerekce": "x"}}'})
    lines.append({"request_id": req[1]["request_id"], "response": '{"gorsel_dogruluk": 3}'})  # son deneme geçersiz
    p = tmp_path / "judge.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    scores = rubric.read_judge(p, key)
    assert scores.judge_ok.sum() == len(req) - 1
    assert scores.loc[scores.request_id == req[0]["request_id"], "judge_ok"].item()  # yeniden deneme geçerli
    assert scores[scores.arm == "B0"].kanit_tutarliligi.isna().all()
    s = rubric.summarize_scores(scores, n_boot=20)
    b0 = s[(s.arm == "B0") & (s.dimension == "mean_score")].iloc[0]
    assert b0.n_empty == 1 and b0["mean"] == pytest.approx(1.5)

    cal = rubric.calibration_sample(key, n=10)
    assert len(cal) == 10 and set(cal) <= set(key[key.judged].request_id)
    human = scores[["request_id", *rubric.DIMENSIONS]].copy()
    assert (rubric.calibration_table(scores, human).weighted_kappa.dropna() == 1).all()
    assert rubric.weighted_kappa([0, 1, 2, 2], [2, 1, 0, 0]) < 0
    with pytest.raises(ValueError):
        rubric.parse_judge_response('{"gorsel_dogruluk": true, "kanit_tutarliligi": 1, "uydurmadan_kacinma": 1}', True)
