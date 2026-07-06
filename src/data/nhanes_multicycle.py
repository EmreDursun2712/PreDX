"""NHANES multi-cycle download + harmonize + concat.

Pulls cycles D (2005-06) through L (2021-23), runs the same cleaners that
single-cycle uses, harmonizes a handful of variables that changed names
across cycles (race, sleep), tags each row with its cycle, and writes a
single combined imputed CSV ready for layered modeling.

Outputs:
  data/nhanes/processed/nhanes_all_cycles_main_imputed.csv
  data/nhanes/processed/nhanes_multicycle_audit.csv  (rows + missingness per cycle)

Run:
  python -m src.data.nhanes_multicycle
"""
from __future__ import annotations
import sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (NHANES_RAW, NHANES_PROC,
                         NHANES_CYCLES, NHANES_MULTICYCLE_MODULES)
from src.data.nhanes_download import _looks_like_xpt, HEADERS

# ---------------- naming + URLs ----------------

def module_filename(module: str, token: str, style: str) -> str:
    """Return the on-disk filename (matches CDC's naming)."""
    return f"{token}{module}.XPT" if style == "prefix" else f"{module}{token}.XPT"


def cycle_url_patterns(module: str, cycle_year: str, token: str, style: str):
    """All URL patterns to try for a (module, cycle) pair."""
    fn = module_filename(module, token, style)
    fn_lc = fn.replace(".XPT", ".xpt")
    start = cycle_year.split("-")[0]
    return [
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{cycle_year}/{fn}",
        f"https://wwwn.cdc.gov/Nchs/Nhanes/{cycle_year}/{fn_lc}",
        f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start}/DataFiles/{fn_lc}",
    ]


# ---------------- download ----------------

def download_one(module: str, token: str, style: str, cycle_year: str,
                  dest_dir: Path = NHANES_RAW) -> Path | None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    fpath = dest_dir / module_filename(module, token, style)
    if fpath.exists() and fpath.stat().st_size > 0:
        head = fpath.read_bytes()[:80]
        if head.startswith(b"HEADER RECORD"):
            return fpath

    for url in cycle_url_patterns(module, cycle_year, token, style):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if _looks_like_xpt(data):
                fpath.write_bytes(data)
                return fpath
        except Exception:
            continue
    return None


def download_all_cycles():
    print(f"Downloading {len(NHANES_MULTICYCLE_MODULES)} modules x "
           f"{len(NHANES_CYCLES)} cycles = "
           f"{len(NHANES_MULTICYCLE_MODULES) * len(NHANES_CYCLES)} files")
    summary = []
    for code, (year, token, style) in NHANES_CYCLES.items():
        ok, miss = [], []
        for m in NHANES_MULTICYCLE_MODULES:
            p = download_one(m, token, style, year)
            (ok if p else miss).append(m)
        print(f"  cycle {code} ({year}):  ok={len(ok)}  missing={len(miss)} {miss}")
        summary.append({"cycle": code, "year": year, "ok": len(ok),
                         "missing": ",".join(miss)})
    return pd.DataFrame(summary)


# ---------------- per-cycle clean ----------------

def _na(df, cols, codes=(7, 9)):
    for c in cols:
        if c in df.columns:
            df[c] = df[c].replace(list(codes), np.nan)
    return df


def _read_mod(module: str, token: str, style: str) -> pd.DataFrame | None:
    p = NHANES_RAW / module_filename(module, token, style)
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        return pd.read_sas(p, format="xport")
    except Exception as e:
        print(f"    WARN {p.name}: cannot read ({e})")
        return None


def _cycle_code_from_token(token: str, style: str) -> str:
    return token.strip("_").upper() if style == "prefix" else token.lstrip("_")


def clean_cycle(token: str, style: str, cycle_year: str) -> pd.DataFrame | None:
    """Clean one NHANES cycle, returning a wide dataframe.
    Variables that don't exist in that cycle become NaN columns."""

    def R(mod): return _read_mod(mod, token, style)

    # DEMO is mandatory (defines SEQN base)
    d = R("DEMO")
    if d is None:
        return None

    out = pd.DataFrame({"SEQN": d["SEQN"].astype(int)})
    out["cycle"]      = _cycle_code_from_token(token, style)
    out["cycle_year"] = cycle_year
    out["age"]        = d.get("RIDAGEYR")
    out["sex"]        = d.get("RIAGENDR")
    # Race harmonization: RIDRETH3 (added in cycle G) preferred; else RIDRETH1
    if "RIDRETH3" in d.columns:
        out["race"] = d["RIDRETH3"]
    elif "RIDRETH1" in d.columns:
        # Map RIDRETH1 (no Asian category) into the RIDRETH3 space (skip 6)
        # 1 Mex-Am, 2 Other Hisp, 3 NH White, 4 NH Black, 5 Other (treat as 7 Other-Race)
        out["race"] = d["RIDRETH1"].replace({5: 7})
    else:
        out["race"] = np.nan
    out["education"]            = d.get("DMDEDUC2")
    out["income_poverty_ratio"] = d.get("INDFMPIR")
    out["possibly_pregnant"]    = (d.get("RIDEXPRG") == 1).astype(int) \
                                   if "RIDEXPRG" in d.columns else 0
    out = _na(out, ["education"])

    # BMX
    bmx = R("BMX")
    if bmx is not None:
        for src, dst in [("BMXBMI","BMI"), ("BMXWAIST","waist"),
                          ("BMXHT","height"), ("BMXWT","weight")]:
            if src in bmx.columns:
                out = out.merge(bmx[["SEQN", src]].rename(columns={src: dst})
                                  .astype({"SEQN": int}), on="SEQN", how="left")

    # DIQ
    diq = R("DIQ")
    if diq is not None:
        diq = diq.assign(SEQN=diq["SEQN"].astype(int))
        for src, dst in [("DIQ010","doctor_diabetes"),
                          ("DIQ160","doctor_prediabetes"),
                          ("DIQ170","health_risk_diabetes"),
                          ("DIQ050","insulin_now"),
                          ("DIQ070","diabetes_pills")]:
            if src in diq.columns:
                tmp = diq[["SEQN", src]].rename(columns={src: dst})
                tmp = _na(tmp, [dst])
                out = out.merge(tmp, on="SEQN", how="left")

    # GHB
    ghb = R("GHB")
    if ghb is not None and "LBXGH" in ghb.columns:
        out = out.merge(ghb[["SEQN","LBXGH"]].rename(columns={"LBXGH":"HbA1c"})
                         .astype({"SEQN":int}), on="SEQN", how="left")

    # GLU (fasting glucose — target leakage variable, kept for transparency only)
    glu = R("GLU")
    if glu is not None and "LBXGLU" in glu.columns:
        out = out.merge(glu[["SEQN","LBXGLU"]].rename(columns={"LBXGLU":"fasting_glucose"})
                         .astype({"SEQN":int}), on="SEQN", how="left")

    # BPX (manual) for cycles D-J; falls back to BPXO (oscillometric) for P, L
    bpx = R("BPX")
    if bpx is not None:
        bpx = bpx.assign(SEQN=bpx["SEQN"].astype(int))
        sys_cols = [c for c in ["BPXSY1","BPXSY2","BPXSY3"] if c in bpx.columns]
        dia_cols = [c for c in ["BPXDI1","BPXDI2","BPXDI3"] if c in bpx.columns]
        if sys_cols: bpx["sbp"] = bpx[sys_cols].mean(axis=1, skipna=True)
        if dia_cols:
            bpx["dbp"] = bpx[dia_cols].mean(axis=1, skipna=True)
            bpx["dbp"] = bpx["dbp"].where(bpx["dbp"] != 0, np.nan)
        keep = [c for c in ["SEQN","sbp","dbp"] if c in bpx.columns]
        if len(keep) > 1:
            out = out.merge(bpx[keep], on="SEQN", how="left")
    else:
        bpxo = R("BPXO")
        if bpxo is not None:
            bpxo = bpxo.assign(SEQN=bpxo["SEQN"].astype(int))
            sys_cols = [c for c in ["BPXOSY1","BPXOSY2","BPXOSY3"] if c in bpxo.columns]
            dia_cols = [c for c in ["BPXODI1","BPXODI2","BPXODI3"] if c in bpxo.columns]
            if sys_cols: bpxo["sbp"] = bpxo[sys_cols].mean(axis=1, skipna=True)
            if dia_cols:
                bpxo["dbp"] = bpxo[dia_cols].mean(axis=1, skipna=True)
                bpxo["dbp"] = bpxo["dbp"].where(bpxo["dbp"] != 0, np.nan)
            keep = [c for c in ["SEQN","sbp","dbp"] if c in bpxo.columns]
            if len(keep) > 1:
                out = out.merge(bpxo[keep], on="SEQN", how="left")

    # Lipids
    for mod, src, dst in [("TCHOL","LBXTC","total_chol"),
                            ("HDL","LBDHDD","hdl"),
                            ("TRIGLY","LBXTR","triglycerides")]:
        df = R(mod)
        if df is not None and src in df.columns:
            out = out.merge(df[["SEQN", src]].rename(columns={src: dst})
                              .astype({"SEQN":int}), on="SEQN", how="left")

    # SMQ
    smq = R("SMQ")
    if smq is not None and "SMQ020" in smq.columns:
        tmp = smq[["SEQN","SMQ020"]].rename(columns={"SMQ020":"smoker"})
        tmp = _na(tmp, ["smoker"]).astype({"SEQN":int})
        out = out.merge(tmp, on="SEQN", how="left")

    # ALQ
    alq = R("ALQ")
    if alq is not None and "ALQ130" in alq.columns:
        tmp = alq[["SEQN","ALQ130"]].rename(columns={"ALQ130":"drinks_per_day"})
        tmp = _na(tmp, ["drinks_per_day"], codes=(777, 999, 7, 9))
        tmp = tmp.astype({"SEQN":int})
        out = out.merge(tmp, on="SEQN", how="left")

    # PAQ (PAQ605/PAQ620 exist from cycle E onwards; in D the codes were PAD320 etc.
    # For simplicity: if the modern codes are absent, leave NaN.)
    paq = R("PAQ")
    if paq is not None:
        paq = paq.assign(SEQN=paq["SEQN"].astype(int))
        for src, dst in [("PAQ605","phys_active_vigorous"),
                          ("PAQ620","phys_active_moderate")]:
            if src in paq.columns:
                tmp = paq[["SEQN", src]].rename(columns={src: dst})
                tmp = _na(tmp, [dst])
                out = out.merge(tmp, on="SEQN", how="left")

    # SLQ (SLD012 = newer; SLD010H = older)
    slq = R("SLQ")
    if slq is not None:
        col = "SLD012" if "SLD012" in slq.columns else \
              ("SLD010H" if "SLD010H" in slq.columns else None)
        if col is not None:
            tmp = slq[["SEQN", col]].rename(columns={col:"sleep_hours"})
            tmp = tmp.astype({"SEQN":int})
            out = out.merge(tmp, on="SEQN", how="left")

    # MCQ
    mcq = R("MCQ")
    if mcq is not None:
        mcq = mcq.assign(SEQN=mcq["SEQN"].astype(int))
        for src, dst in [("MCQ300C","family_hx_diabetes"),
                          ("MCQ160B","had_chf"),
                          ("MCQ160C","had_chd"),
                          ("MCQ160F","had_stroke")]:
            if src in mcq.columns:
                tmp = mcq[["SEQN", src]].rename(columns={src: dst})
                tmp = _na(tmp, [dst])
                out = out.merge(tmp, on="SEQN", how="left")

    return out


# ---------------- target + filter + impute ----------------

def derive_target(df: pd.DataFrame) -> pd.DataFrame:
    def _t3(h):
        if pd.isna(h): return np.nan
        if h < 5.7: return "Normal"
        if h < 6.5: return "Prediabetes"
        return "Diabetes"
    df["target_3class"] = df["HbA1c"].apply(_t3)
    df["target_binary"] = df["target_3class"].map(
        {"Normal": 0, "Prediabetes": 1, "Diabetes": 1})
    return df


def filter_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["age"] >= 12].copy()
    df = df[df["HbA1c"].notna()].copy()
    if "BMI" in df.columns:
        df.loc[(df["BMI"] < 12) | (df["BMI"] > 80), "BMI"] = np.nan
    if "waist" in df.columns:
        df.loc[(df["waist"] < 40) | (df["waist"] > 200), "waist"] = np.nan
    return df.reset_index(drop=True)


CATEGORICAL = {"sex","race","education","smoker",
               "phys_active_vigorous","phys_active_moderate",
               "family_hx_diabetes","had_chf","had_chd","had_stroke",
               "possibly_pregnant",
               "doctor_diabetes","doctor_prediabetes",
               "health_risk_diabetes","insulin_now","diabetes_pills",
               "cycle"}


def simple_impute(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    skip = {"SEQN","target_3class","target_binary","HbA1c","cycle","cycle_year"}
    for c in out.columns:
        if c in skip: continue
        if c in CATEGORICAL or out[c].dtype == object:
            mode = out[c].mode(dropna=True)
            if len(mode):
                out[c] = out[c].fillna(mode.iloc[0])
        else:
            med = out[c].median()
            if pd.notna(med):
                out[c] = out[c].fillna(med)
    return out


# ---------------- main ----------------

def main():
    NHANES_PROC.mkdir(parents=True, exist_ok=True)

    print(">> Downloading all cycles ...")
    dl_summary = download_all_cycles()

    print("\n>> Cleaning each cycle ...")
    frames = []
    audit_rows = []
    for code, (year, token, style) in NHANES_CYCLES.items():
        print(f"  cycle {code} ({year}, {style}={token})")
        df = clean_cycle(token, style, year)
        if df is None or df.empty or "HbA1c" not in df.columns:
            print(f"    SKIP (no DEMO or no HbA1c)")
            continue
        df = derive_target(df)
        df = filter_rows(df)
        print(f"    -> rows after age>=12 & HbA1c: {len(df)}")
        audit_rows.append({"cycle": code, "year": year, "n_rows": len(df),
                            "n_features": df.shape[1]})
        frames.append(df)

    if not frames:
        print("\nNO usable cycles. Abort.")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\n>> Combined: {combined.shape}")
    print("   per-cycle counts:")
    print(combined["cycle"].value_counts().sort_index().to_string())

    print("\n>> Imputation ...")
    imp = simple_impute(combined)
    out_path = NHANES_PROC / "nhanes_all_cycles_main_imputed.csv"
    imp.to_csv(out_path, index=False)
    print(f"   wrote {out_path}  ({out_path.stat().st_size/1024/1024:.1f} MB)")

    # Audit
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(NHANES_PROC / "nhanes_multicycle_audit.csv", index=False)
    print(f"   wrote nhanes_multicycle_audit.csv")

    print("\n>> Target distribution (3-class):")
    print(imp["target_3class"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
