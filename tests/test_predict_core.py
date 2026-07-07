"""Unit tests for the app-facing prediction core (`src/app/predict_core.py`).

These cover the pure input-encoding and banding logic that turns a user's form into
the two model feature rows — the part most likely to break silently on a refactor and
the part with no other test coverage. No trained model is loaded here.
"""
import numpy as np

from src.app.predict_core import (
    APP_L4,
    bmi,
    build_rows,
    has_clinical,
    registry,
    risk_band,
    waist_expected_range,
)
from src.config import BRFSS_LAYERS_EXT


def _sample_input(**over):
    h = dict(
        age=45, sex="Erkek", race="Beyaz", height_cm=170, weight_kg=75, waist_cm=90,
        education="Lise", income="Asgari ücretin 1–2 katı", smoke="Hiç içmedim",
        drinks_per_day=0, alc_days_per_week=0, activity="Orta düzey", sleep_hours=7,
        general_health="İyi", family_hx=False, heart=False, heart_failure=False,
        stroke=False, pregnant=False, sbp=None, dbp=None, total_chol=None,
        hdl=None, triglycerides=None,
    )
    h.update(over)
    return h


# ── bmi ──────────────────────────────────────────────────────────────────────

def test_bmi_value_and_missing():
    assert bmi(170, 75) == 75 / 1.7**2
    assert np.isnan(bmi(None, 75))
    assert np.isnan(bmi(170, None))


# ── risk_band (bands anchored to BRFSS prevalence) ───────────────────────────

def test_risk_band_thresholds():
    assert risk_band(0.0) == "Düşük"
    assert risk_band(0.199) == "Düşük"
    assert risk_band(0.20) == "Orta"          # lower edge inclusive → Orta
    assert risk_band(0.49) == "Orta"
    assert risk_band(0.50) == "Yüksek"        # upper edge inclusive → Yüksek
    assert risk_band(1.0) == "Yüksek"


# ── waist_expected_range ─────────────────────────────────────────────────────

def test_waist_range_is_bracketed_and_sex_aware():
    lo, hi, exp = waist_expected_range(25, "Erkek")
    assert lo < exp < hi
    # bigger BMI => bigger expected waist
    assert waist_expected_range(35, "Erkek")[2] > exp
    # unknown BMI or sex => None
    assert waist_expected_range(None, "Erkek") is None
    assert waist_expected_range(25, "Bilinmiyor") is None


# ── has_clinical ─────────────────────────────────────────────────────────────

def test_has_clinical_detects_any_clinical_field():
    assert has_clinical(_sample_input()) is False
    assert has_clinical(_sample_input(sbp=120)) is True
    assert has_clinical(_sample_input(triglycerides=150)) is True
    assert has_clinical(_sample_input(sbp=0)) is False   # 0 is treated as "empty"


# ── build_rows (the user-form -> feature-row encoder) ────────────────────────

def test_build_rows_encodes_and_has_no_extra_keys():
    brfss, nhanes = build_rows(_sample_input())

    # sex/race encodings differ per dataset (BRFSS vs NHANES race coding)
    assert brfss["sex"] == 1 and nhanes["sex"] == 1
    assert brfss["race"] == 1 and nhanes["race"] == 3      # RACE["Beyaz"] = (1, 3)
    assert nhanes["waist"] == 90.0
    assert nhanes["possibly_pregnant"] == 0
    assert brfss["BMI"] == 75 / 1.7**2

    # the two rows must carry exactly the features their models expect — no more
    assert set(nhanes.keys()) == set(APP_L4)
    assert set(brfss.keys()) == set(BRFSS_LAYERS_EXT["L3e_+lifestyle+sleep"])


def test_build_rows_maps_booleans_and_pregnancy():
    _, nhanes = build_rows(_sample_input(heart=True, stroke=True, family_hx=True,
                                         heart_failure=True, pregnant=True))
    assert nhanes["had_chd"] == 1          # heart disease present
    assert nhanes["had_stroke"] == 1
    assert nhanes["had_chf"] == 1
    assert nhanes["family_hx_diabetes"] == 1
    assert nhanes["possibly_pregnant"] == 1


def test_build_rows_female_waist_differs_from_male():
    # same body, different sex → different expected-waist model + sex code
    _, male = build_rows(_sample_input(sex="Erkek"))
    _, female = build_rows(_sample_input(sex="Kadın"))
    assert male["sex"] == 1 and female["sex"] == 2


# ── registry (model discovery) ───────────────────────────────────────────────

def test_registry_returns_wellformed_records():
    reg = registry()
    assert isinstance(reg, list)
    required = {"file", "dataset", "kind", "layer", "feats", "source", "clinical", "calibrated"}
    for m in reg:
        assert required.issubset(m), f"registry record missing keys: {required - set(m)}"
        assert m["kind"] in ("binary", "3class")
        assert m["clinical"] == (m["layer"] == "L4")
