"""NHANES J cleaning + merge + target derivation.

Outputs:
  data/nhanes/processed/nhanes_2017_2018_raw_clean.csv
  data/nhanes/processed/nhanes_2017_2018_main_imputed.csv
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import NHANES_RAW, NHANES_PROC


# ---------- helpers ----------
def _na(df: pd.DataFrame, cols, codes=(7, 9)) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(list(codes), np.nan)
    return df


def _read_xpt(name: str) -> pd.DataFrame:
    p = NHANES_RAW / f"{name}.XPT"
    return pd.read_sas(p, format="xport")


# ---------- per-module cleaners ----------
def clean_demo() -> pd.DataFrame:
    df = _read_xpt("DEMO_J")
    out = pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "age": df["RIDAGEYR"],
        "sex": df["RIAGENDR"],
        "race": df["RIDRETH3"],
        "education": df.get("DMDEDUC2"),
        "income_poverty_ratio": df.get("INDFMPIR"),
        "RIDEXPRG_raw": df.get("RIDEXPRG"),
        "WTMEC2YR": df.get("WTMEC2YR"),
        "WTINT2YR": df.get("WTINT2YR"),
        "SDMVPSU": df.get("SDMVPSU"),
        "SDMVSTRA": df.get("SDMVSTRA"),
    })
    out = _na(out, ["education"])
    # Possibly-pregnant flag (RIDEXPRG: 1=pregnant, 2=not, 3=cannot ascertain).
    # Only asked of women 20-44; missing = "not asked" -> 0.
    out["possibly_pregnant"] = (out["RIDEXPRG_raw"] == 1).astype(int)
    return out.drop(columns=["RIDEXPRG_raw"])


def clean_bmx() -> pd.DataFrame:
    df = _read_xpt("BMX_J")
    return pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "BMI": df["BMXBMI"],
        "waist": df["BMXWAIST"],
        "height": df["BMXHT"],
        "weight": df["BMXWT"],
    })


def clean_diq() -> pd.DataFrame:
    df = _read_xpt("DIQ_J")
    out = pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "doctor_diabetes": df.get("DIQ010"),
        "doctor_prediabetes": df.get("DIQ160"),
        "health_risk_diabetes": df.get("DIQ170"),
        "insulin_now": df.get("DIQ050"),
        "diabetes_pills": df.get("DIQ070"),
    })
    return _na(out, ["doctor_diabetes", "doctor_prediabetes",
                     "health_risk_diabetes", "insulin_now", "diabetes_pills"])


def clean_ghb() -> pd.DataFrame:
    df = _read_xpt("GHB_J")
    return pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "HbA1c": df["LBXGH"],
    })


def clean_glu() -> pd.DataFrame:
    df = _read_xpt("GLU_J")
    return pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "fasting_glucose": df.get("LBXGLU"),
    })


def clean_bpx() -> pd.DataFrame:
    df = _read_xpt("BPX_J")
    sys_cols = [c for c in ["BPXSY1", "BPXSY2", "BPXSY3"] if c in df.columns]
    dia_cols = [c for c in ["BPXDI1", "BPXDI2", "BPXDI3"] if c in df.columns]
    sbp = df[sys_cols].mean(axis=1, skipna=True) if sys_cols else np.nan
    dbp = df[dia_cols].mean(axis=1, skipna=True) if dia_cols else np.nan
    dbp = dbp.where(dbp != 0, np.nan)   # cuff failure
    return pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "sbp": sbp, "dbp": dbp,
    })


def clean_tchol() -> pd.DataFrame:
    df = _read_xpt("TCHOL_J")
    return pd.DataFrame({"SEQN": df["SEQN"].astype(int), "total_chol": df["LBXTC"]})


def clean_hdl() -> pd.DataFrame:
    df = _read_xpt("HDL_J")
    return pd.DataFrame({"SEQN": df["SEQN"].astype(int), "hdl": df["LBDHDD"]})


def clean_trigly() -> pd.DataFrame:
    df = _read_xpt("TRIGLY_J")
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int),
                        "triglycerides": df.get("LBXTR")})
    if "LBDLDL" in df.columns:
        out["ldl"] = df["LBDLDL"]
    return out


def clean_smq() -> pd.DataFrame:
    df = _read_xpt("SMQ_J")
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int),
                        "smoker": df.get("SMQ020")})
    return _na(out, ["smoker"])


def clean_alq() -> pd.DataFrame:
    df = _read_xpt("ALQ_J")
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int),
                        "drinks_per_day": df.get("ALQ130")})
    return _na(out, ["drinks_per_day"], codes=(777, 999, 7, 9))


def clean_paq() -> pd.DataFrame:
    df = _read_xpt("PAQ_J")
    out = pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "phys_active_vigorous": df.get("PAQ605"),
        "phys_active_moderate": df.get("PAQ620"),
    })
    return _na(out, ["phys_active_vigorous", "phys_active_moderate"])


def clean_slq() -> pd.DataFrame:
    df = _read_xpt("SLQ_J")
    # SLD012 = usual hours of sleep on weekdays (cycle J)
    col = "SLD012" if "SLD012" in df.columns else ("SLD010H" if "SLD010H" in df.columns else None)
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int),
                        "sleep_hours": df[col] if col else np.nan})
    return out


def clean_mcq() -> pd.DataFrame:
    df = _read_xpt("MCQ_J")
    out = pd.DataFrame({
        "SEQN": df["SEQN"].astype(int),
        "family_hx_diabetes": df.get("MCQ300C"),
        "had_chf": df.get("MCQ160B"),
        "had_chd": df.get("MCQ160C"),
        "had_stroke": df.get("MCQ160F"),
    })
    return _na(out, ["family_hx_diabetes", "had_chf", "had_chd", "had_stroke"])


# ---------- merge + target ----------
def assemble() -> pd.DataFrame:
    df = clean_demo()
    for cleaner in [clean_bmx, clean_diq, clean_ghb, clean_glu, clean_bpx,
                    clean_tchol, clean_hdl, clean_trigly,
                    clean_smq, clean_alq, clean_paq, clean_slq, clean_mcq]:
        try:
            df = df.merge(cleaner(), on="SEQN", how="left")
        except Exception as e:
            print(f"  WARNING {cleaner.__name__} failed: {e}")
    return df


def derive_target(df: pd.DataFrame) -> pd.DataFrame:
    def _t3(h):
        if pd.isna(h): return np.nan
        if h < 5.7:  return "Normal"
        if h < 6.5:  return "Prediabetes"
        return "Diabetes"
    df["target_3class"] = df["HbA1c"].apply(_t3)
    df["target_binary"] = df["target_3class"].map(
        {"Normal": 0, "Prediabetes": 1, "Diabetes": 1})
    return df


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    # age >= 12 (HbA1c clinically meaningful from adolescence per user spec)
    df = df[df["age"] >= 12].copy()
    # HbA1c required (otherwise target undefined)
    df = df[df["HbA1c"].notna()].copy()
    # Sanity ranges
    df.loc[df["BMI"] < 12, "BMI"] = np.nan
    df.loc[df["BMI"] > 80, "BMI"] = np.nan
    df.loc[df["waist"] < 40, "waist"] = np.nan
    df.loc[df["waist"] > 200, "waist"] = np.nan
    return df.reset_index(drop=True)


# ---------- imputation for main_imputed file ----------
def simple_impute(df: pd.DataFrame, categorical: set[str]) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in {"SEQN", "target_3class", "target_binary", "HbA1c"}: continue
        if c in categorical or out[c].dtype == object:
            mode = out[c].mode(dropna=True)
            if len(mode):
                out[c] = out[c].fillna(mode.iloc[0])
        else:
            out[c] = out[c].fillna(out[c].median())
    return out


def main():
    NHANES_PROC.mkdir(parents=True, exist_ok=True)
    print("Assembling NHANES J ...")
    df = assemble()
    print(f"  raw merged: {df.shape}")

    df = derive_target(df)
    df = filter_rows(df)
    print(f"  after age>=12 & HbA1c present: {df.shape}")
    print(f"  target_3class:\n{df['target_3class'].value_counts()}")
    print(f"  target_binary:\n{df['target_binary'].value_counts()}")

    # raw cleaned
    raw_out = NHANES_PROC / "nhanes_2017_2018_raw_clean.csv"
    df.to_csv(raw_out, index=False)
    print(f"  wrote {raw_out}")

    # imputed for direct modeling
    CATEGORICAL = {"sex", "race", "education",
                   "smoker", "phys_active_vigorous", "phys_active_moderate",
                   "family_hx_diabetes", "had_chf", "had_chd", "had_stroke",
                   "possibly_pregnant",
                   "doctor_diabetes", "doctor_prediabetes",
                   "health_risk_diabetes", "insulin_now", "diabetes_pills"}
    imp = simple_impute(df, CATEGORICAL)
    imp_out = NHANES_PROC / "nhanes_2017_2018_main_imputed.csv"
    imp.to_csv(imp_out, index=False)
    print(f"  wrote {imp_out}")

    # missingness audit
    audit = df.isna().mean().sort_values(ascending=False).to_frame("missing_frac")
    audit.to_csv(NHANES_PROC / "nhanes_missingness_audit.csv")
    print(f"  wrote missingness audit")


if __name__ == "__main__":
    main()
