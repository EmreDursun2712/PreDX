"""Property tests protecting the project's core integrity claim.

The whole point of PreDx is that **no diagnostic / diagnosis-aware variable is ever
fed to a screening model** — that is what turns it from "do you have diabetes?" into
"is your risk high?". These tests pin that invariant so a future refactor that lets a
leaky variable slip into a served layer fails CI instead of silently inflating AUROC.

Forbidden in any screening layer:
  * glycemic labs that *define* the target — HbA1c / fasting glucose (raw + harmonized),
  * diagnosis-aware questionnaire items — "told you have diabetes", insulin, pills, etc.
They are allowed in exactly one place: the research-only `+diagnosis_aware` ceiling
layer, which is never served by the app.
"""
from src.app.predict_core import APP_LAYERS, CLINICAL
from src.config import (
    BRFSS_LAYERS,
    BRFSS_LAYERS_EXT,
    BRFSS_NON_PREDICTIVE,
    NHANES_LAYERS_EXTENDED,
    NHANES_LAYERS_MAIN,
    NHANES_LEAKAGE,
)

# Harmonized names of the diagnosis-aware block (quarantined to the ceiling model).
DIAGNOSIS_AWARE = {
    "doctor_diabetes", "doctor_prediabetes",
    "health_risk_diabetes", "insulin_now", "diabetes_pills",
}
# Glycemic measurements that define the target (raw + harmonized spellings).
GLYCEMIC = {"HbA1c", "fasting_glucose", "LBXGH", "LBXGLU"}

# Anything here must never appear as a feature in a screening layer.
FORBIDDEN_IN_SCREENING = DIAGNOSIS_AWARE | GLYCEMIC | set(NHANES_LEAKAGE)


def _all_screening_layers():
    """(name, feature_list) for every layer that is actually used to screen."""
    for name, feats in NHANES_LAYERS_MAIN.items():
        yield f"NHANES_MAIN/{name}", feats
    for name, feats in APP_LAYERS.items():          # the served app layers (incl. L4 clinical)
        yield f"APP/{name}", feats
    for name, feats in BRFSS_LAYERS_EXT.items():
        yield f"BRFSS/{name}", feats


def test_no_leakage_variable_in_any_screening_layer():
    for name, feats in _all_screening_layers():
        leaked = FORBIDDEN_IN_SCREENING.intersection(feats)
        assert not leaked, f"leakage variable(s) {leaked} present in screening layer {name}"


def test_app_clinical_layer_is_non_glycemic():
    # L4 in the app unlocks blood pressure + lipids only — never a glycemic lab.
    assert not GLYCEMIC.intersection(CLINICAL)
    assert not DIAGNOSIS_AWARE.intersection(CLINICAL)
    assert set(CLINICAL) == {"sbp", "dbp", "total_chol", "hdl", "triglycerides"}


def test_diagnosis_aware_vars_exist_but_are_quarantined():
    # They must live in exactly the research ceiling layer, nowhere else.
    ceiling = set(NHANES_LAYERS_EXTENDED["L4_+diagnosis_aware"])
    assert DIAGNOSIS_AWARE.issubset(ceiling), "ceiling layer lost its diagnosis-aware vars"


def test_ceiling_layer_is_L3_plus_exactly_the_diagnosis_block():
    l3 = set(NHANES_LAYERS_MAIN["L3_+lifestyle"])
    ceiling = set(NHANES_LAYERS_EXTENDED["L4_+diagnosis_aware"])
    assert ceiling - l3 == DIAGNOSIS_AWARE, "ceiling adds something other than the diagnosis block"


def test_training_leakage_filter_strips_everything_forbidden():
    """Replicates train_nhanes' main-model filter and asserts nothing forbidden survives."""
    union = sorted({f for feats in NHANES_LAYERS_MAIN.values() for f in feats})
    filtered = [f for f in union if f not in NHANES_LEAKAGE and f not in DIAGNOSIS_AWARE]
    assert not FORBIDDEN_IN_SCREENING.intersection(filtered)


def test_brfss_non_predictive_columns_never_used_as_features():
    for name, feats in {**BRFSS_LAYERS, **BRFSS_LAYERS_EXT}.items():
        bad = BRFSS_NON_PREDICTIVE.intersection(feats)
        assert not bad, f"non-predictive column(s) {bad} used as feature in {name}"
