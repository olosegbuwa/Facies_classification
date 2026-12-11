# Core-to-Grid Carbonate Facies & HFU Modeling — E11 Platform (Central Luconia)

Reproducible Python pipeline accompanying the revised *Energy Geoscience* manuscript:
**Integrated Machine Learning and 3D Geostatistical Modelling for Spatial Facies Prediction in Complex Carbonates: Implications for CO2 Storage**

## Analytical Scope (`E11_MASTER_SUPPLEMENTARY_CODE.py`)

All modeling runs use a single deterministic seed (`random_state = 42`) across two quantitative phases:

1. **Phase 1 — Core Hydraulic Flow Unit (HFU) Stratification & Petrographic Reconciliation (`n = 288` RCAL plugs; `n = 106` thin sections):**
   - Computes Reservoir Quality Index (`RQI = 0.0314 * sqrt(k / phi_e)`), Normalized Pore-to-Grain Volume Ratio (`phi_z = phi_e / (1 - phi_e)`), and Flow Zone Indicator (`FZI = RQI / phi_z`).
   - Evaluates unsupervised K-Means (`init="k-means++"`, `n_init=20`, `random_state=42`) across `k = 2` to `k = 10` on unscaled `log10(FZI)` (`k = 4` retained for HFU 1–4).
   - Cross-tabulates depositional facies (`n = 106` thin-section labels) across HFU 1–4 and generates within-facies RCAL porosity/permeability boxplots.

2. **Phase 2 — Depth-Blocked, Group-Separated 1D Electro-Facies Benchmarking (`n = 106` thin-section-verified intervals):**
   - Derives `15` deterministic wireline-log and stratigraphic-horizon predictors (`GR`, `Log_RES`, `RHOB`, `NPHI`, `DT`, `PHI_ND`, `SPI`, `VDOLO_log`, `GR_Roll5/7`, `RHOB_Roll5/7`, `DT_Roll5/7`, `Norm_Depth`), excluding core-plug porosity/permeability inputs.
   - Applies centered rolling averages (`window = 5, 7`, `min_periods = 1`), linear depth interpolation across 3 missing `DT` values in `E11-3`, physical clipping bounds (`PHI_D, PHI_S in [0.001, 0.50]`; `VDOLO_log in [0, 1]`; `Norm_Depth in [0, 1]`), and fold-internal `StandardScaler` for KNN.
   - Benchmarks **Random Forest** (`n_estimators=300, max_depth=4, min_samples_leaf=2, max_features="sqrt"`), **XGBoost** (`n_estimators=70, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0, gamma=0.2, objective="multi:softprob", eval_metric="mlogloss"`), and **KNN** (`Pipeline(StandardScaler + KNeighborsClassifier(n_neighbors=7, weights="distance"))`) under deterministic 5-fold `StratifiedGroupKFold(n_splits=5, block_size=5)`.
   - Outputs `Student-t` (`df = 4`, `t_0.975,4 = 2.7764`) 95% confidence intervals, pooled out-of-fold (`OOF`) confusion matrices, TreeExplainer global `|SHAP|` feature attributions, Leave-One-Well-Out (`LOWO`) diagnostics, and `block_size = 3, 5, 7` sensitivity tables (`Supplementary Tables S1–S2`).

## Repository Contents

```text
├── E11_MASTER_SUPPLEMENTARY_CODE.py   # End-to-end deterministic workflow (Phases 1–2)
├── requirements.txt                   # Pinned minimum package versions
├── outputs/                           # Published aggregate tables & diagnostics (non-proprietary)
│   ├── CM_OOF_*.csv
│   ├── Table3_HFU_Summary_288.csv
│   ├── Table4_CV_AllModels.csv
│   ├── Table5_Benchmarking_AllModels.csv
│   ├── Table6_OOF_Report_*.csv
│   ├── Table7_LOWO_AllModels.csv
│   ├── Table_Facies_by_HFU_*.csv
│   ├── Table_S1_Partition_5Fold_106.csv
│   ├── Table_S2_BlockSize_Sensitivity.csv
│   └── Table_SHAP_RF_FINAL.csv
├── CITATION.cff
├── LICENSE
└── .gitignore
```

## Usage

Run in **Google Colab**, **VS Code / Jupyter**, or any **local Python 3 environment** (`Windows`, `macOS`, `Linux`) using open-source PyPI libraries:

```bash
pip install -r requirements.txt

# 1. Quick reproducible smoke test (no proprietary data required; writes to ./outputs_demo)
python E11_MASTER_SUPPLEMENTARY_CODE.py --demo

# 2. Run on your own carbonate well files (.xlsx or .csv)
python E11_MASTER_SUPPLEMENTARY_CODE.py --wells path/to/well_1.xlsx path/to/well_2.csv

# 3. Interactive mode (prompts for file paths / Colab upload / --demo if ./data is empty)
python E11_MASTER_SUPPLEMENTARY_CODE.py
```

Required columns for user-supplied `.xlsx` / `.csv` files:
- **Phase 1 only (RCAL HFU replication):** `Porosity` (% `[0–100]` or fractional `[0–1]`) and `Permeability` (`mD`), plus optional `Facie` / `Facies` (for facies cross-tabulation & boxplots).
- **Full Phases 1–2 (with ML benchmarking):** `Depth` (or `Core Depth`), `GR`, `RES`, `RHOB`, `NPHI`, `DT`, `Facie` (`Porosity` and `Permeability` optional if running Phase 2 only; optional `Well` / `Source_Well`, `Top_C`, `Base_C`).

On Google Colab, the script detects the runtime, mounts Google Drive (or lets you type `upload` when prompted), and auto-installs `xgboost` / `shap` if absent; locally, it reads from `E11_DATA_DIR` (`./data` by default) and writes to `E11_OUT_DIR` (`./outputs` by default, or `./outputs_demo` under `--demo`).

## Data Availability

Raw wireline logs, Routine Core Analysis (RCAL) plug tables, and core/petrographic records from the E11 Field are proprietary to PETRONAS / Universiti Teknologi PETRONAS and cannot be redistributed publicly. All algorithms, predictor formulas, hyperparameter configurations, cross-validation partitions (`Supplementary Table S1`), and aggregate benchmark outputs are archived in this repository for full methodological reproducibility.
