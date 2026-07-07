"""End-to-end smoke test of the served prediction path (marked `slow`).

Loads the actual calibrated `.joblib` app models and runs a full prediction, so a
broken model file, a feature-order mismatch, or a serialization break is caught. It
is skipped automatically when no model artifacts are present (e.g. a fresh CI
checkout), so it never produces a false failure — run it locally after
`make rebuild-models`, or with `pytest -m slow`.
"""
import pytest

from src.app.predict_core import has_clinical, predict_all, registry

pytestmark = pytest.mark.slow

_H = dict(
    age=55, sex="Kadın", race="Beyaz", height_cm=165, weight_kg=82, waist_cm=98,
    education="Lise", income="Asgari ücretin 1–2 katı", smoke="Bıraktım",
    drinks_per_day=0, alc_days_per_week=0, activity="Hareketsiz", sleep_hours=6,
    general_health="Orta", family_hx=True, heart=False, heart_failure=False,
    stroke=False, pregnant=False, sbp=None, dbp=None, total_chol=None,
    hdl=None, triglycerides=None,
)


def _require_models():
    if not registry():
        pytest.skip("no model artifacts present (run make rebuild-models)")


def test_predict_all_runs_and_is_wellformed():
    _require_models()
    res = predict_all(_H)
    assert res, "predict_all returned nothing despite models being present"
    for r in res:
        if r.get("skipped"):
            continue
        if r["kind"] == "binary":
            assert 0.0 <= r["at_risk"] <= 1.0
            assert r["band"] in ("Düşük", "Orta", "Yüksek")
        else:
            probs = [r["Normal"], r["Prediabetes"], r["Diabetes"]]
            assert all(0.0 <= p <= 1.0 for p in probs)
            assert abs(sum(probs) - 1.0) < 1e-6


def test_headline_served_model_is_available():
    _require_models()
    res = predict_all(_H)
    headline = [r for r in res if r["dataset"] == "NHANES-MC"
                and r["kind"] == "binary" and r["layer"] == "L3" and not r.get("skipped")]
    assert headline, "headline NHANES-MC binary L3 model did not produce a prediction"


def test_L4_is_gated_on_clinical_input():
    _require_models()
    # no clinical entered → every L4 record is skipped
    no_clin = predict_all(_H)
    assert not has_clinical(_H)
    l4 = [r for r in no_clin if r["layer"] == "L4"]
    if l4:  # only meaningful if L4 models exist
        assert all(r.get("skipped") for r in l4)

    # clinical entered → at least one L4 record is computed
    with_clin = predict_all({**_H, "sbp": 135, "dbp": 88, "total_chol": 210,
                             "hdl": 45, "triglycerides": 180})
    l4c = [r for r in with_clin if r["layer"] == "L4" and not r.get("skipped")]
    assert l4c, "L4 stayed skipped even though clinical values were provided"
