import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.circle_iou import circle_intersection_area, circle_iou, pairwise_iou
from src.evaluation.matching import match_center, match_iou, match_points, match_soft
from src.evaluation.metrics import (
    copy_rate,
    count_mae,
    evaluate_geometry_record,
    evaluate_image,
    largest_k,
    pooled_hallucination_rate,
    precision_recall_f1,
    summarize,
)
from src.evaluation.run_evaluation import _count_only
from src.evaluation.statistical_analysis import (
    CONFIRMATORY_TESTS,
    bootstrap_mean_ci,
    bootstrap_micro_f1_ci,
    holm_correction,
    make_arm,
    mcnemar_exact,
    run_confirmatory_tests,
    wilcoxon_paired,
)
from src.dataset.annotation_utils import build_geometry_record


# ---------------- circle IoU (D15) ----------------

def test_identical_circles_iou_one():
    assert circle_iou((5, 5, 3), (5, 5, 3)) == pytest.approx(1.0)


def test_disjoint_and_tangent_zero():
    assert circle_iou((0, 0, 1), (5, 0, 1)) == 0.0
    assert circle_iou((0, 0, 1), (2, 0, 1)) == 0.0


def test_contained_circle():
    # r=1 içinde r=2: IoU = 1/4
    assert circle_iou((0, 0, 2), (0.5, 0, 1)) == pytest.approx(0.25)


def test_partial_overlap_known_value():
    # Birim daireler, d=1: kesişim = 2π/3 − √3/2
    expected_inter = 2 * math.pi / 3 - math.sqrt(3) / 2
    assert circle_intersection_area((0, 0, 1), (1, 0, 1)) == pytest.approx(expected_inter)
    assert circle_iou((0, 0, 1), (1, 0, 1)) == pytest.approx(expected_inter / (2 * math.pi - expected_inter))


def test_iou_symmetric_and_monte_carlo():
    rng = np.random.default_rng(0)
    c1, c2 = (10.0, 10.0, 6.0), (14.0, 12.0, 4.0)
    assert circle_iou(c1, c2) == pytest.approx(circle_iou(c2, c1))
    pts = rng.uniform(0, 25, size=(400_000, 2))
    in1 = np.hypot(pts[:, 0] - 10, pts[:, 1] - 10) <= 6
    in2 = np.hypot(pts[:, 0] - 14, pts[:, 1] - 12) <= 4
    mc = (in1 & in2).sum() / (in1 | in2).sum()
    assert circle_iou(c1, c2) == pytest.approx(mc, abs=5e-3)


def test_zero_radius_and_negative():
    assert circle_iou((0, 0, 0), (0, 0, 1)) == 0.0
    with pytest.raises(ValueError):
        circle_iou((0, 0, -1), (0, 0, 1))


def test_pairwise_matches_scalar():
    rng = np.random.default_rng(1)
    a = np.column_stack([rng.uniform(0, 50, 20), rng.uniform(0, 50, 20), rng.uniform(1, 10, 20)])
    b = np.column_stack([rng.uniform(0, 50, 15), rng.uniform(0, 50, 15), rng.uniform(1, 10, 15)])
    m = pairwise_iou(a, b)
    ref = np.array([[circle_iou(x, y) for y in b] for x in a])
    np.testing.assert_allclose(m, ref, atol=1e-12)
    assert pairwise_iou(np.zeros((0, 3)), b).shape == (0, 15)


# ---------------- matching (D16, D17) ----------------

def test_match_iou_one_to_one():
    ref = np.array([[10, 10, 5], [40, 40, 5]])
    pred = np.array([[10, 10, 5], [10.5, 10, 5], [80, 80, 5]])  # iki tahmin aynı kratere
    m = match_iou(pred, ref)
    assert m.tp == 1 and m.fp == 2 and m.fn == 1
    assert m.unmatched_ref == [1]


def test_match_iou_default_is_proposal_assign_then_filter(monkeypatch):
    # Bilinen IoU matrisi: A-r1=0.9, A-r2=0.55, B-r1=0.6, B-r2=0.3
    import src.evaluation.matching as mt

    iou = np.array([[0.9, 0.55], [0.6, 0.3]])
    monkeypatch.setattr(mt, "pairwise_iou", lambda a, b: iou)
    circles = np.ones((2, 3))
    # Öneri (§2.7): 1−IoU toplamı en küçük atama A-r1, B-r2; B-r2 eşik altı → 1 eşleşme
    m = mt.match_iou(circles, circles)
    assert m.tp == 1 and m.pairs == [(0, 0)] and m.method == "iou"
    # Duyarlılık varyantı: eşik önce uygulanır → A-r2, B-r1 → 2 eşleşme
    m2 = mt.match_iou(circles, circles, threshold_before_assignment=True)
    assert m2.tp == 2 and m2.method == "iou_prefilter"


def test_match_iou_modes_agree_on_clear_case():
    ref = np.array([[0, 0, 10], [40, 0, 10]])
    pred = np.array([[1, 0, 10], [41, 0, 10]])
    assert match_iou(pred, ref).tp == match_iou(pred, ref, threshold_before_assignment=True).tp == 2


def test_match_empty_inputs():
    assert match_iou(np.zeros((0, 3)), np.array([[1, 1, 1]])).fn == 1
    assert match_iou(np.array([[1, 1, 1]]), []).fp == 1


def test_soft_match_rules():
    ref = np.array([[100, 100, 20]])
    assert match_soft(np.array([[104, 100, 22]]), ref).tp == 1   # d=0.2r, %10
    assert match_soft(np.array([[106, 100, 20]]), ref).tp == 0   # d=0.3r
    assert match_soft(np.array([[100, 100, 26]]), ref).tp == 0   # %30 yarıçap


def test_center_and_point_matching():
    ref = np.array([[50, 50, 10]])
    assert match_center(np.array([[55, 55]]), ref).tp == 1
    assert match_center(np.array([[65, 50]]), ref).tp == 0
    assert match_points([[0, 0], [10, 0]], [[1, 0]], 2).tp == 1
    # (N,3) daire girdisi yarıçap sütunu atılarak doğru işlenmeli
    assert match_points([[0, 0, 5], [10, 0, 5]], [[1, 0, 5]], 2).tp == 1


# ---------------- metrics (D18–D23) ----------------

def test_prf_empty_rules():
    assert precision_recall_f1(0, 0, 0) == (1.0, 1.0, 1.0)
    p, r, f = precision_recall_f1(0, 0, 3)
    assert math.isnan(p) and r == 0 and f == 0
    p, r, f = precision_recall_f1(0, 2, 0)
    assert p == 0 and math.isnan(r) and f == 0
    assert precision_recall_f1(2, 4, 2) == (0.5, 1.0, pytest.approx(2 / 3))


def test_evaluate_image_full():
    ref = np.array([[10, 10, 5], [40, 40, 8]])
    pred = np.array([[10, 10, 5.5], [90, 90, 4]])
    res = evaluate_image(ref, pred, pred_count=3)
    assert res["tp"] == 1 and res["fp"] == 1 and res["fn"] == 1
    assert res["count_abs_error"] == 1
    assert res["radius_rel_error_mean"] == pytest.approx(0.1)
    assert res["hallucination_rate"] == 0.5 and res["hallucination_any"]


def test_evaluate_center_only_uses_center_matching():
    ref = np.array([[10, 10, 5]])
    res = evaluate_image(ref, np.array([[11, 11]]))
    assert res["method"] == "center" and res["tp"] == 1
    assert math.isnan(res["radius_rel_error_mean"])
    with pytest.raises(ValueError):
        evaluate_image(ref, np.array([[11, 11]]), method="iou")


def test_parse_failure_policies():
    ref = np.array([[10, 10, 5]])
    inc = evaluate_image(ref, None, parse_failed=True)
    assert inc["included"] and inc["count_abs_error"] == 1 and inc["recall"] == 0
    exc = evaluate_image(ref, None, parse_failed=True, parse_failure_policy="exclude")
    assert not exc["included"] and math.isnan(exc["f1"])


def test_no_prediction_hallucination_undefined():
    res = evaluate_image(np.array([[10, 10, 5]]), np.zeros((0, 3)))
    assert math.isnan(res["hallucination_rate"]) and res["hallucination_any"] is False


def test_copy_rate_uses_soft_match():
    ref = np.array([[10, 10, 5], [40, 40, 5]])
    evidence = np.array([[10, 10, 20], [70, 70, 20]])
    # 1. tahmin: merkez 4 px (≤ 0,25·20), yarıçap %10 → kopya
    # 2. tahmin: merkez 4 px ama yarıçap %50 farklı → kopya değil
    # 3. tahmin: hiçbir adaya yakın değil
    pred = np.array([[14, 10, 22], [70, 74, 30], [200, 200, 5]])
    res = evaluate_image(ref, pred, evidence_px=evidence)
    assert res["copy_rate"] == pytest.approx(1 / 3)
    # Konum sorusu (yalnızca merkez): yalnızca merkez koşulu
    assert copy_rate(np.array([[14, 10], [70, 74]]), evidence) == 1.0
    assert copy_rate(np.array([[16, 10]]), evidence) == 0.0  # 6 px > 5 px
    assert np.isnan(copy_rate(np.zeros((0, 3)), evidence))


def test_size_question_top_k():
    ref = np.array([[10, 10, 3], [50, 50, 12], [90, 90, 8], [130, 130, 10]])
    np.testing.assert_allclose(largest_k(ref, 3)[:, 2], [12, 10, 8])
    pred = np.array([[50, 50, 12], [130, 130, 10], [90, 90, 8]])
    res = evaluate_image(ref, pred, ref_top_k=3)
    assert res["n_ref"] == 3 and res["recall"] == 1.0
    assert evaluate_image(ref, pred)["recall"] == 0.75


def test_k1_geometry_record_evaluation():
    ref = build_geometry_record("img", 200, 100, [(50, 50, 10)], "oracle")
    det = build_geometry_record("img", 200, 100, [(51, 50, 10), (150, 50, 5)], "hough")
    res = evaluate_geometry_record(det, ref)
    assert res["tp"] == 1 and res["fp"] == 1 and res["geometry_source"] == "hough"


def test_summarize():
    ref = np.array([[10, 10, 5]])
    rows = [
        evaluate_image(ref, np.array([[10, 10, 5]])),
        evaluate_image(ref, None, parse_failed=True),
        evaluate_image(ref, None, parse_failed=True, parse_failure_policy="exclude"),
    ]
    s = summarize(rows)
    assert s["n_images"] == 3 and s["n_included"] == 2 and s["n_parse_failed"] == 2
    assert s["micro_f1"] == pytest.approx(2 / 3)
    assert s["count_mae"] == pytest.approx(0.5)
    assert count_mae([1, float("nan"), 3]) == 2


def test_summarize_count_rows_are_undefined():
    """Sayım satırlarında P/R/F1 ve halüsinasyon tanımsızdır; 1,0 ya da 0,0 değil."""
    ref = np.array([[10, 10, 5], [40, 40, 5]])
    counts = [_count_only(evaluate_image(ref, None, pred_count=n)) for n in (2, 5)]
    s = summarize(counts)
    for k in ("micro_precision", "micro_recall", "micro_f1", "macro_f1",
              "hallucination_rate_pooled", "hallucination_any_share"):
        assert math.isnan(s[k]), k
    assert s["count_mae"] == pytest.approx(1.5)
    # Gerçek "iki küme de boş" kuralı konum satırlarında korunur.
    empty = summarize([evaluate_image(np.zeros((0, 3)), np.zeros((0, 3)))])
    assert empty["micro_f1"] == 1.0
    # Karışık grupta tanımsız satırlar konum özetini bozmaz.
    loc = evaluate_image(ref, np.array([[10, 10, 5], [90, 90, 5]]))
    mixed = summarize([loc, *counts])
    assert mixed["micro_f1"] == pytest.approx(0.5)
    assert mixed["hallucination_rate_pooled"] == pytest.approx(0.5)
    assert mixed["hallucination_any_share"] == 1.0


def test_pooled_hallucination_rate_skips_nan():
    assert pooled_hallucination_rate([1, np.nan, 2], [4, np.nan, 4]) == pytest.approx(3 / 8)
    assert math.isnan(pooled_hallucination_rate([np.nan], [np.nan]))
    assert math.isnan(pooled_hallucination_rate([], []))


# ---------------- statistics (D24–D27) ----------------

def test_holm_against_manual():
    adj, rej = holm_correction([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert rej.tolist() == [True, False, False, True]


def test_wilcoxon_and_effect():
    rng = np.random.default_rng(3)
    b = rng.normal(5, 1, 60)
    a = b + 1 + rng.normal(0, 0.2, 60)
    r = wilcoxon_paired(a, b)
    assert r["p_value"] < 1e-6 and r["effect_size_rb"] == pytest.approx(1.0)
    same = wilcoxon_paired([1, 2, 3], [1, 2, 3])
    assert same["p_value"] == 1.0


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 10
    b = [False] * 10 + [False] * 10
    r = mcnemar_exact(a, b)
    assert r["n10"] == 10 and r["n01"] == 0
    assert r["p_value"] == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_bootstrap_deterministic_and_contains_estimate():
    v = np.arange(100, dtype=float)
    c1 = bootstrap_mean_ci(v, n_boot=500, seed=1)
    c2 = bootstrap_mean_ci(v, n_boot=500, seed=1)
    assert c1 == c2 and c1["ci_low"] < 49.5 < c1["ci_high"]
    f = bootstrap_micro_f1_ci([1, 1, 0], [1, 2, 0], [1, 1, 1], n_boot=200)
    assert f["estimate"] == pytest.approx(4 / 6)


def test_confirmatory_pipeline_nine_tests():
    rng = np.random.default_rng(7)
    arms = {"B0", "B2-hough", "B3-hough", "B3-oracle", "B3-corrupted"}
    rows = []
    for arm in sorted(arms):
        for i in range(40):
            rows.append({
                "arm": arm, "image_id": f"img{i}",
                "count_abs_error": float(rng.integers(0, 6)),
                "f1": float(rng.uniform()),
                "hallucination_any": bool(rng.integers(0, 2)),
            })
    out = run_confirmatory_tests(pd.DataFrame(rows), n_boot=100)
    assert len(out) == len(CONFIRMATORY_TESTS) == 9
    assert (out["p_holm"] >= out["p_value"]).all()
    assert make_arm("B0", None) == "B0" and make_arm("B3", "hough") == "B3-hough"
