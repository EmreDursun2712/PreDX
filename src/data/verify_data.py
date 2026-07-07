"""Reproducibility guard for the derived data tables.

The datasets are not tracked in git (large, regenerable from CDC), so there is no
built-in way to confirm that a regenerated `data/` matches the exact tables the
reported numbers came from. This module fills that gap without DVC infrastructure:
a SHA-256 manifest of the model-input CSVs plus a portable verifier.

  python -m src.data.verify_data --write   # (re)generate data/CHECKSUMS.sha256
  python -m src.data.verify_data           # verify current files against it

Behaviour is CI-friendly: if *none* of the tracked files are present (a fresh
checkout with no data), it prints a notice and exits 0 rather than failing.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "CHECKSUMS.sha256"

# The derived tables the pipeline + reported metrics depend on (relative to repo root).
TRACKED = [
    "data/nhanes/processed/nhanes_2017_2018_raw_clean.csv",
    "data/nhanes/processed/nhanes_2017_2018_main_imputed.csv",
    "data/nhanes/processed/nhanes_all_cycles_main_RAW.csv",
    "data/nhanes/processed/nhanes_all_cycles_main_imputed.csv",
    "data/brfss/brfss_core_2020_2023_imputed.csv",
    "data/brfss/brfss_extended_2020_2023_imputed.csv",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest() -> int:
    lines, missing = [], []
    for rel in TRACKED:
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        digest = _sha256(p)
        print(f"  {digest[:12]}…  {rel}")
        lines.append(f"{digest}  {rel}")
    if missing:
        print(f"WARNING: {len(missing)} file(s) absent, not written:\n  " + "\n  ".join(missing))
    MANIFEST.write_text("\n".join(lines) + "\n")
    print(f"Wrote {MANIFEST.relative_to(ROOT)} ({len(lines)} entries).")
    return 0


def verify() -> int:
    if not MANIFEST.exists():
        print(f"No manifest at {MANIFEST.relative_to(ROOT)} — run: python -m src.data.verify_data --write")
        return 1
    expected = {}
    for line in MANIFEST.read_text().splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest

    present = [rel for rel in expected if (ROOT / rel).exists()]
    if not present:
        print("No data files present (fresh checkout) — skipping checksum verification.")
        return 0

    ok, bad, missing = [], [], []
    for rel, digest in expected.items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif _sha256(p) == digest:
            ok.append(rel)
        else:
            bad.append(rel)

    for rel in ok:
        print(f"  OK    {rel}")
    for rel in missing:
        print(f"  MISS  {rel}")
    for rel in bad:
        print(f"  FAIL  {rel}  (checksum mismatch)")
    print(f"\n{len(ok)} ok, {len(bad)} mismatched, {len(missing)} missing.")
    return 1 if bad else 0


def main() -> int:
    if "--write" in sys.argv:
        return write_manifest()
    return verify()


if __name__ == "__main__":
    raise SystemExit(main())
