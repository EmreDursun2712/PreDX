"""Central configuration: paths, constants, feature blocks, leakage variables."""
from pathlib import Path

# -- Paths --
ROOT          = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT / "data"
BRFSS_DIR     = DATA_DIR / "brfss"
NHANES_RAW    = DATA_DIR / "nhanes" / "raw"
NHANES_PROC   = DATA_DIR / "nhanes" / "processed"
OUTPUTS       = ROOT / "outputs"
FIGURES       = OUTPUTS / "figures"
REPORTS       = ROOT / "reports"
CODEBOOKS     = ROOT / "codebooks"

for p in [NHANES_RAW, NHANES_PROC, OUTPUTS, FIGURES, REPORTS]:
    p.mkdir(parents=True, exist_ok=True)

# -- Global --
SEED          = 42
CLASSES_3     = ["Normal", "Prediabetes", "Diabetes"]
CLASSES_BIN   = ["Normal", "AtRisk"]

# -- NHANES J URLs (CDC) --
NHANES_BASE_URL = "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/"

NHANES_MODULES = {
    # required by user spec
    "DEMO_J":   "demographics",
    "BMX_J":    "body measurements",
    "DIQ_J":    "diabetes questionnaire (target only)",
    "GHB_J":    "glycohemoglobin / HbA1c (target only)",
    # recommended additions for richer features
    "BPX_J":    "blood pressure",
    "GLU_J":    "fasting plasma glucose (target only)",
    "TCHOL_J":  "total cholesterol",
    "HDL_J":    "HDL",
    "TRIGLY_J": "triglycerides / LDL",
    "SMQ_J":    "smoking",
    "ALQ_J":    "alcohol",
    "PAQ_J":    "physical activity",
    "SLQ_J":    "sleep",
    "MCQ_J":    "medical conditions / family history",
}

# -- NHANES multi-cycle (D 2005-06 ... L 2021-23) --
# Cycle J (2017-2018) is REPLACED by P_ (Pre-Pandemic 2017-March 2020), CDC's
# official combined release that supersedes J after COVID disrupted cycle K.
# P_ is a strict superset of J, so no overlap with the other cycles.
# Tuple: (cycle_year, token, naming_style)
#   - naming_style "suffix" => file is <MODULE><token>.XPT  e.g. DEMO_D.XPT
#   - naming_style "prefix" => file is <token><MODULE>.XPT  e.g. P_DEMO.XPT
NHANES_CYCLES = {
    "D": ("2005-2006", "_D", "suffix"),
    "E": ("2007-2008", "_E", "suffix"),
    "F": ("2009-2010", "_F", "suffix"),
    "G": ("2011-2012", "_G", "suffix"),
    "H": ("2013-2014", "_H", "suffix"),
    "I": ("2015-2016", "_I", "suffix"),
    "P": ("2017-2020", "P_", "prefix"),  # Pre-Pandemic combined, supersedes J
    "L": ("2021-2023", "_L", "suffix"),  # newest cycle, post-pandemic
}

# Modules to fetch per cycle (suffix added automatically).
# BPXO (oscillometric BP) is the CDC replacement for BPX starting with cycle P;
# we try both and harmonize column names in clean_cycle.
NHANES_MULTICYCLE_MODULES = [
    "DEMO", "BMX", "DIQ", "GHB",        # core (target + key features)
    "BPX", "BPXO",                       # blood pressure (old + new instrument)
    "GLU", "TCHOL", "HDL", "TRIGLY",
    "SMQ", "ALQ", "PAQ", "SLQ", "MCQ",
]

# -- Leakage guards --
# NHANES variables that must never appear in features when target is HbA1c-derived
NHANES_LEAKAGE = {
    "LBXGH",          # HbA1c (defines target)
    "LBXGLU",         # fasting glucose (also diagnostic)
    "DIQ010",         # ever told you have diabetes
    "DIQ050",         # taking insulin
    "DIQ070",         # taking diabetic pills
    "DIQ160",         # ever told prediabetes
    "DIQ170",         # ever told at risk
}

# BRFSS columns that must not be used as predictive features
BRFSS_NON_PREDICTIVE = {"SEQNO", "year", "target", "sample_weight", "strata", "psu"}

# -- BRFSS feature blocks (matches user spec layers) --
BRFSS_LAYERS = {
    "L1_demographics":  ["age", "sex", "race"],
    "L2_+anthro":       ["age", "sex", "race", "BMI"],
    "L3_+lifestyle":    ["age", "sex", "race", "BMI",
                          "education", "income", "smoker", "heavy_drinker",
                          "physical_activity", "general_health",
                          "heart_disease", "stroke"],
}
# Extended adds sleep_hours (only present in extended CSV)
BRFSS_LAYERS_EXT = {
    **BRFSS_LAYERS,
    "L3e_+lifestyle+sleep": BRFSS_LAYERS["L3_+lifestyle"] + ["sleep_hours"],
}

BRFSS_CATEGORICAL = {
    "sex", "race", "education", "income", "smoker", "heavy_drinker",
    "physical_activity", "general_health", "heart_disease", "stroke",
}

# -- NHANES feature blocks --
# Main model: leakage-free, early risk assessment
NHANES_LAYERS_MAIN = {
    "L1_demographics":  ["age", "sex", "race"],
    "L2_+anthro":       ["age", "sex", "race", "BMI", "waist"],
    "L3_+lifestyle":    ["age", "sex", "race", "BMI", "waist",
                          "education", "income_poverty_ratio",
                          "smoker", "drinks_per_day",
                          "phys_active_vigorous", "phys_active_moderate",
                          "sleep_hours", "family_hx_diabetes",
                          "had_chf", "had_chd", "had_stroke",
                          "sbp", "dbp",
                          "total_chol", "hdl", "triglycerides",
                          "possibly_pregnant"],
}

# Extended adds DIQ awareness + treatment variables (LEAKAGE-AWARE; for comparison)
NHANES_LAYERS_EXTENDED = {
    **NHANES_LAYERS_MAIN,
    "L4_+diagnosis_aware": NHANES_LAYERS_MAIN["L3_+lifestyle"] + [
        "doctor_diabetes", "doctor_prediabetes",
        "health_risk_diabetes", "insulin_now", "diabetes_pills",
    ],
}

NHANES_CATEGORICAL = {
    "sex", "race", "education",
    "smoker", "phys_active_vigorous", "phys_active_moderate",
    "family_hx_diabetes", "had_chf", "had_chd", "had_stroke",
    "possibly_pregnant",
    "doctor_diabetes", "doctor_prediabetes",
    "health_risk_diabetes", "insulin_now", "diabetes_pills",
}
