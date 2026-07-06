# Data directory

**Datasets are intentionally not tracked in git** (~589 MB, and freely
regenerable from CDC). This folder is kept only for its structure and this note.
A future phase will version these artifacts with DVC.

## Expected layout

```
data/
├── brfss/
│   ├── brfss_core_2020_2023_imputed.csv       (~180 MB)   cleaned + imputed
│   ├── brfss_extended_2020_2023_imputed.csv   (~187 MB)   + sleep
│   └── Cleaning_Process/BRFSS_Cleaning_Preprocessing.ipynb
└── nhanes/
    ├── raw/            CDC .XPT modules (8 cycles, ~201 MB)
    └── processed/      single-cycle (J) + multi-cycle (MC) CSVs (~21 MB)
```

## How to regenerate

**NHANES** (fully automated — downloads from CDC, cleans, harmonizes cycles):

```bash
make data
# equivalently:
python -m src.data.nhanes_download
python -m src.data.nhanes_clean
python -m src.data.nhanes_multicycle
```

**BRFSS** — the cleaned CSVs are produced by
`brfss/Cleaning_Process/BRFSS_Cleaning_Preprocessing.ipynb` from the raw CDC
BRFSS annual files (2020–2023). See the notebook and `codebooks/brfss/` for the
variable mapping. Raw BRFSS annual files: <https://www.cdc.gov/brfss/annual_data/>

## Sources

- **BRFSS** — CDC Behavioral Risk Factor Surveillance System, 2020–2023.
- **NHANES** — CDC/NCHS National Health and Nutrition Examination Survey, 2005–2023.

Both are public, de-identified US public-health survey datasets.
