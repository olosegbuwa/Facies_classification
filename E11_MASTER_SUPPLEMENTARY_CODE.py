# ==============================================================================
# E11 CARBONATE RESERVOIR CHARACTERIZATION — MASTER REPRODUCIBLE CODE (R2 FINAL)
# ==============================================================================
# Cross-platform open-source Python 3 workflow (Google Colab, VS Code, Jupyter,
# Windows / macOS / Linux CLI) covering all phases reported in Energy Geoscience:
#   Phase 1: Unsupervised K-Means HFU Delineation on log10(FZI) (n = 288 RCAL)
#            + 106 Thin-Section Facies x HFU Reconciliation & phi-k Boxplots.
#   Phase 2: Supervised 4-Class Electro-Facies Benchmarking strictly on
#            Thin-Section-Verified Intervals (ZERO ML-imputed labels)
#            using 15 deterministic wireline-log + stratigraphic features:
#              - Random Forest (Selected: max_depth=4, min_samples_leaf=2)
#              - XGBoost       (max_depth=2, n_estimators=70, reg_lambda=2.0)
#              - KNN           (StandardScaler + k=7, distance-weighted)
#            Evaluated via 5-Fold Depth-Blocked StratifiedGroupKFold (block=5),
#            Student-t 95% CI, Synchronized Confusion Matrices, Global SHAP,
#            and Leave-One-Cored-Well-Out (LOWO) Cross-Well Diagnostics.
#
# Usage modes:
#   1. Default E11 data in ./data or E11_DATA_DIR (auto-detected on Colab/local)
#   2. User-supplied well files (.xlsx / .csv) via --wells or interactive prompt
#   3. Built-in synthetic carbonate smoke test via --demo (writes to outputs_demo/)
#
# Deterministic seed = 42.
# ==============================================================================

import argparse
import hashlib
import importlib.util
import os
import sys
import warnings

import joblib
import matplotlib

# Select non-interactive backend only on headless non-notebook environments
IN_COLAB = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
if not IN_COLAB and "ipykernel" not in sys.modules and os.name != "nt" and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

XGBClassifier = None
shap = None


def ensure_phase2_dependencies():
    """Load open-source xgboost and shap libraries (auto-install on Colab; warn locally if absent)."""
    global XGBClassifier, shap
    if XGBClassifier is None:
        try:
            from xgboost import XGBClassifier as _XGBClassifier
            XGBClassifier = _XGBClassifier
        except ImportError:
            if IN_COLAB:
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "xgboost"])
                from xgboost import XGBClassifier as _XGBClassifier
                XGBClassifier = _XGBClassifier
            else:
                print(
                    "[WARN] 'xgboost' not installed — skipping XGBoost and running Random Forest & KNN "
                    "(run 'pip install -r requirements.txt' for the full 3-model benchmark)."
                )
    if shap is None:
        try:
            import shap as _shap
            shap = _shap
        except ImportError:
            if IN_COLAB:
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])
                import shap as _shap
                shap = _shap
            else:
                print(
                    "[WARN] 'shap' not installed — skipping Fig 11 SHAP export "
                    "(run 'pip install -r requirements.txt' for SHAP explanations)."
                )

SEED = 42
np.random.seed(SEED)

# Exact Petrel Well-Top Horizon Depths (ft MD) for consistent E11 stratigraphic datum
HORIZONS_MD = {
    "E11-2 (AA)": (5587.29, 6722.12),  # Top-C, Base-C (ft MD)
    "E11-3 (BB)": (5499.19, 6542.88),  # Top-C, Base-C (ft MD)
}

LOG_COLS = ["GR", "RES", "RHOB", "NPHI", "DT"]
FEATURES = [
    "GR", "Log_RES", "RHOB", "NPHI", "DT",
    "PHI_ND", "SPI", "VDOLO_log",
    "GR_Roll5", "RHOB_Roll5", "DT_Roll5",
    "GR_Roll7", "RHOB_Roll7", "DT_Roll7",
    "Norm_Depth",
]
E11_FACIES_ORDER = ["Floatstone", "Grainstone", "Packstone", "Mud/Wackestone"]
SHAP_COLORS = ["#2b83ba", "#abdda4", "#fdae61", "#d7191c"]


# ==============================================================================
# 0. CROSS-PLATFORM PATHS, CLI & INTERACTIVE DATA-INPUT HELPERS
# ==============================================================================
def get_base_dir():
    """Return script directory safely across CLI, VS Code Interactive, and Jupyter."""
    return os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()


def parse_cli_args():
    """Parse CLI arguments while ignoring Jupyter/Colab kernel flags."""
    parser = argparse.ArgumentParser(
        description="E11 Carbonate Facies & HFU Modeling Pipeline (Phase 1 & Phase 2)"
    )
    parser.add_argument(
        "--wells",
        nargs="+",
        default=None,
        help="Path(s) to one or more .xlsx or .csv well files.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory to search for well files (overrides E11_DATA_DIR / ./data).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (overrides E11_OUT_DIR / ./outputs).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end with synthetic schema-matched carbonate test data (saves to outputs_demo/).",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt on stdin when data files are missing; raise FileNotFoundError.",
    )
    args, _ = parser.parse_known_args()
    return args


def resolve_default_dirs(args):
    """Resolve input and output directories across Google Colab and local Python."""
    base_dir = get_base_dir()
    use_colab_drive = IN_COLAB and not args.demo and not args.wells and not args.data_dir
    if use_colab_drive:
        try:
            from google.colab import drive
            if not os.path.exists("/content/drive/MyDrive"):
                drive.mount("/content/drive")
        except Exception:
            pass
    if IN_COLAB and os.path.exists("/content/drive/MyDrive") and not args.demo and not args.wells:
        default_in = "/content/drive/MyDrive/"
        default_out = "/content/drive/MyDrive/Facies excel NEW/Revision_R2_MASTER_OUTPUTS/"
    else:
        default_in = os.path.join(base_dir, "data")
        default_out = os.path.join(base_dir, "outputs")

    input_dir = args.data_dir or os.getenv("E11_DATA_DIR", default_in)
    if args.out_dir:
        out_dir = args.out_dir
    elif args.demo:
        out_dir = os.path.join(base_dir, "outputs_demo")
    else:
        out_dir = os.getenv("E11_OUT_DIR", default_out)
    os.makedirs(out_dir, exist_ok=True)
    return input_dir, out_dir


def is_interactive(args):
    """Return True when terminal stdin, Jupyter, or Google Colab can accept user input."""
    if args.non_interactive:
        return False
    return IN_COLAB or ("ipykernel" in sys.modules) or sys.stdin.isatty()


def sha256_file(path):
    """Return truncated SHA-256 checksum for data provenance verification."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def try_find_e11_files(input_dir):
    """Return (aa_path, bb_path) if both E11 workbooks exist, else None."""
    def _first(candidates):
        for rel in candidates:
            p = os.path.join(input_dir, rel)
            if os.path.exists(p):
                return p
        return None

    aa = _first(["well_AA Facie.xlsx", "Facies excel NEW/well_AA Facie.xlsx", "well_AA.xlsx"])
    bb = _first(["well_BB Facie.xlsx", "Facies excel NEW/well_BB Facie.xlsx", "well_BB.xlsx"])
    return (aa, bb) if (aa and bb) else None


def read_well_table(path):
    """Read an .xlsx or .csv well table into a DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file extension '{ext}' for {path}. Use .xlsx or .csv.")


def print_required_schema():
    """Print expected table columns so external users can format their own data cleanly."""
    print(
        "\nExpected well-table columns (.xlsx or .csv, one file per well or multi-well with 'Well' column):\n"
        "  - Depth        : 'Core Depth' or 'Depth' (measured depth in ft)\n"
        "  - Wireline logs: GR, RES, RHOB, NPHI, DT\n"
        "  - Phase 1 HFU  : Porosity (% [0-100]), Permeability (mD)   [optional if running Phase 2 only]\n"
        "  - Phase 2 ML   : Facie (text labels, e.g. Floatstone, Grainstone, Packstone, Mud/Wackestone)\n"
        "  - Optional     : Well / Source_Well, Top_C, Base_C (otherwise min/max depth per well is used)\n"
    )


def generate_synthetic_demo_data(seed=SEED):
    """Generate a synthetic, schema-matched 2-well carbonate dataset for smoke-testing."""
    rng = np.random.default_rng(seed)
    facies_pool = ["Packstone", "Mud/Wackestone", "Floatstone", "Grainstone"]
    wells_cfg = [
        ("Demo_Well_1", 5600.0, 6500.0, 160, 62),
        ("Demo_Well_2", 5500.0, 6350.0, 140, 48),
    ]
    frames = []
    for wname, d_top, d_bot, n_rcal, n_ts in wells_cfg:
        depths = np.sort(rng.uniform(d_top + 20.0, d_bot - 20.0, size=n_rcal))
        rel_d = (depths - d_top) / (d_bot - d_top)
        # Assign synthetic facies with slight stratigraphic trend + mixing
        probs = np.column_stack([
            0.40 - 0.15 * rel_d,   # Packstone
            0.25 + 0.20 * rel_d,   # Mud/Wackestone
            0.20 * np.ones_like(rel_d),  # Floatstone
            0.15 - 0.05 * rel_d,   # Grainstone
        ])
        probs = np.clip(probs, 0.05, None)
        probs /= probs.sum(axis=1, keepdims=True)
        fac_all = [rng.choice(facies_pool, p=p) for p in probs]
        ts_idx = set(rng.choice(n_rcal, size=n_ts, replace=False).tolist())

        por = np.clip(14.0 + 4.5 * rel_d + rng.normal(0, 4.2, size=n_rcal), 2.0, 35.0)
        perm = np.clip(10 ** (0.16 * por - 2.2 + rng.normal(0, 0.75, size=n_rcal)), 0.01, 500.0)
        gr = np.clip(22.0 + 18.0 * rel_d + rng.normal(0, 6.0, size=n_rcal), 5.0, 95.0)
        res = np.clip(10 ** (1.2 - 0.03 * por + rng.normal(0, 0.25, size=n_rcal)), 0.5, 200.0)
        rhob = np.clip(2.71 - (por / 100.0) * 1.65 + rng.normal(0, 0.04, size=n_rcal), 2.0, 2.88)
        nphi = np.clip((por / 100.0) + rng.normal(0.01, 0.02, size=n_rcal), 0.01, 0.45)
        dt = np.clip(48.0 + 1.4 * por + rng.normal(0, 3.5, size=n_rcal), 47.0, 120.0)

        df_w = pd.DataFrame({
            "Depth": np.round(depths, 2),
            "GR": np.round(gr, 3),
            "RES": np.round(res, 3),
            "RHOB": np.round(rhob, 4),
            "NPHI": np.round(nphi, 4),
            "DT": np.round(dt, 3),
            "Porosity": np.round(por, 2),
            "Permeability": np.round(perm, 4),
            "Facie": [fac_all[i] if i in ts_idx else np.nan for i in range(n_rcal)],
            "Source_Well": wname,
            "Top_C": d_top,
            "Base_C": d_bot,
        })
        frames.append(df_w)
    return frames, True


def _colab_upload_paths():
    """Upload well files inside a live Colab kernel and return saved paths."""
    try:
        from google.colab import files
        uploaded = files.upload()
    except Exception as exc:
        raise RuntimeError(
            "Colab browser upload widget requires running via '%run E11_MASTER_SUPPLEMENTARY_CODE.py' "
            "inside a notebook cell (not '!python ...'), or uploading files via the left sidebar and entering their path."
        ) from exc
    paths = []
    for fname, content in uploaded.items():
        dst = os.path.join("/content", fname)
        with open(dst, "wb") as f:
            f.write(content)
        paths.append(dst)
    return paths


def collect_user_paths(input_dir, interactive):
    """Collect custom well file paths interactively, including Colab file upload."""
    if not interactive:
        print_required_schema()
        raise FileNotFoundError(
            f"Default E11 workbooks not found in '{input_dir}'.\n"
            "Supply your own files via '--wells well1.xlsx well2.xlsx' or '--data-dir DIR',\n"
            "or run a synthetic smoke test with '--demo'."
        )

    print(f"\nDefault proprietary E11 workbooks were not found in: {input_dir}")
    print_required_schema()
    print("Choose an option:")
    print("  [1] Supply your own .xlsx / .csv well file path(s) or folder")
    if IN_COLAB:
        print("      (or type 'upload' to upload files directly from your computer)")
    print("  [2] Run synthetic schema-matched demo (--demo) -> outputs_demo/")
    print("  [3] Exit")

    choice = input("\nSelect option [1/2/3]: ").strip().lower()
    if choice in ("2", "demo"):
        return None, True
    if choice not in ("1", "upload"):
        raise FileNotFoundError(
            f"No data supplied. Place well files in '{input_dir}', pass '--wells', or run with '--demo'."
        )

    if IN_COLAB and choice == "upload":
        return _colab_upload_paths(), False

    raw = input("Enter file path(s) separated by commas, or a folder path: ").strip()
    if IN_COLAB and raw.lower() == "upload":
        return _colab_upload_paths(), False

    entries = [os.path.expanduser(p.strip().strip('"').strip("'")) for p in raw.split(",") if p.strip()]
    resolved = []
    for entry in entries:
        if os.path.isdir(entry):
            for fname in sorted(os.listdir(entry)):
                if fname.lower().endswith((".xlsx", ".xls", ".csv")) and not fname.startswith("~$"):
                    resolved.append(os.path.join(entry, fname))
        elif os.path.exists(entry):
            resolved.append(entry)
        else:
            raise FileNotFoundError(f"Supplied path does not exist: {entry}")

    if not resolved:
        raise FileNotFoundError("No .xlsx or .csv files found in the supplied input.")
    return resolved, False


def load_well_dataframes(args, input_dir):
    """Load default E11 files, CLI-supplied files, interactive files, or synthetic demo."""
    is_demo = bool(args.demo)
    if is_demo:
        print("\n[DEMO MODE] Running synthetic schema-matched carbonate test dataset (no proprietary data).")
        return generate_synthetic_demo_data(SEED)

    # 1. Explicit CLI --wells
    if args.wells:
        frames = []
        for p in args.wells:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Well file not found: {p}")
            print(f"Loaded User File: {p} (SHA256: {sha256_file(p)})")
            df_w = read_well_table(p)
            if "Source_Well" not in df_w.columns:
                if "Well" in df_w.columns:
                    df_w["Source_Well"] = df_w["Well"].astype(str)
                else:
                    df_w["Source_Well"] = os.path.splitext(os.path.basename(p))[0]
            frames.append(df_w)
        return frames, False

    # 2. Exact E11 frozen workbooks
    e11_pair = try_find_e11_files(input_dir)
    if e11_pair:
        aa_path, bb_path = e11_pair
        print(f"Frozen Workbook AA: {aa_path} (SHA256: {sha256_file(aa_path)})")
        print(f"Frozen Workbook BB: {bb_path} (SHA256: {sha256_file(bb_path)})")
        df_aa = read_well_table(aa_path)
        df_aa["Source_Well"] = "E11-2 (AA)"
        df_bb = read_well_table(bb_path)
        df_bb["Source_Well"] = "E11-3 (BB)"
        return [df_aa, df_bb], False

    # 3. Interactive fallback prompt or --demo option
    user_paths, chose_demo = collect_user_paths(input_dir, is_interactive(args))
    if chose_demo:
        print("\n[DEMO MODE] Running synthetic schema-matched carbonate test dataset.")
        return generate_synthetic_demo_data(SEED)

    frames = []
    for p in user_paths:
        print(f"Loaded User File: {p} (SHA256: {sha256_file(p)})")
        df_w = read_well_table(p)
        if "Source_Well" not in df_w.columns:
            if "Well" in df_w.columns:
                df_w["Source_Well"] = df_w["Well"].astype(str)
            else:
                df_w["Source_Well"] = os.path.splitext(os.path.basename(p))[0]
        frames.append(df_w)
    return frames, False


def get_horizon_bounds(df_w, wname, interactive):
    """Return (top_c, base_c) using E11 Petrel tops, table columns, prompt, or min/max depth."""
    if wname in HORIZONS_MD:
        return HORIZONS_MD[wname]
    if "Top_C" in df_w.columns and "Base_C" in df_w.columns:
        return float(df_w["Top_C"].dropna().iloc[0]), float(df_w["Base_C"].dropna().iloc[0])
    d_min, d_max = float(df_w["Depth_ft"].min()), float(df_w["Depth_ft"].max())
    if interactive:
        ans = input(
            f"Optional Top-C,Base-C depths (ft MD) for '{wname}' [Enter for auto {d_min:.2f},{d_max:.2f}]: "
        ).strip()
        if ans:
            parts = [float(x.strip()) for x in ans.split(",")]
            if len(parts) == 2 and parts[1] > parts[0]:
                return parts[0], parts[1]
    return d_min, d_max


# ==============================================================================
# 1. PREPROCESSING & 15 DETERMINISTIC CARBONATE-PHYSICS FEATURES
# ==============================================================================
def prepare_features(raw_frames, interactive):
    """Validate schema, normalize aliases, and derive 15 log features when wireline logs are present."""
    combined = pd.concat(raw_frames, ignore_index=True)

    # Support common user header variants while keeping E11 schema exact
    if "Facie" not in combined.columns and "Facies" in combined.columns:
        combined["Facie"] = combined["Facies"]
    if "Depth" not in combined.columns and "DEPTH" in combined.columns:
        combined["Depth"] = combined["DEPTH"]

    has_logs = all(c in combined.columns for c in LOG_COLS)
    has_rcal = {"Porosity", "Permeability"}.issubset(combined.columns)
    if not has_logs and not has_rcal:
        raise KeyError(
            "Input data must include wireline logs (GR, RES, RHOB, NPHI, DT) and/or RCAL columns (Porosity, Permeability)."
        )

    if "Core Depth" in combined.columns and "Depth" in combined.columns:
        combined["Depth_ft"] = combined["Core Depth"].fillna(combined["Depth"])
    elif "Core Depth" in combined.columns:
        combined["Depth_ft"] = combined["Core Depth"]
    elif "Depth" in combined.columns:
        combined["Depth_ft"] = combined["Depth"]
    elif not has_logs and has_rcal:
        combined["Depth_ft"] = np.arange(len(combined), dtype=float)
    else:
        raise KeyError("Input data must contain a 'Core Depth' or 'Depth' column.")

    if not has_logs:
        missing_logs = [c for c in LOG_COLS if c not in combined.columns]
        print(f"\n[INFO] Wireline log column(s) {missing_logs} not found — running Phase 1 RCAL HFU mode only.")
        return combined

    processed = []
    for wname, grp in combined.groupby("Source_Well", sort=False):
        d = grp.copy()
        d.sort_values("Depth_ft", inplace=True)
        d.reset_index(drop=True, inplace=True)
        for col in LOG_COLS:
            d[col] = pd.to_numeric(d[col], errors="coerce")
            n_miss = int(d[col].isna().sum())
            if n_miss > 0:
                print(f"Linearly interpolated {n_miss} missing {col} values in {wname}")
                d[col] = d[col].interpolate(method="linear", limit_direction="both")
        top_c, base_c = get_horizon_bounds(d, wname, interactive)
        span = max(base_c - top_c, 1e-6)
        d["Norm_Depth"] = np.clip((d["Depth_ft"] - top_c) / span, 0.0, 1.0)
        processed.append(d)

    df_all = pd.concat(processed, ignore_index=True)
    df_all.sort_values(["Source_Well", "Depth_ft"], inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    # 15 Deterministic Wireline-Log & Stratigraphic Features (computable across all wells)
    df_all["Log_RES"] = np.log10(df_all["RES"].clip(lower=1e-3))
    phi_d = np.clip((2.71 - df_all["RHOB"]) / (2.71 - 1.0), 0.001, 0.50)
    df_all["PHI_ND"] = np.sqrt((df_all["NPHI"].clip(0.001, 0.50) ** 2 + phi_d ** 2) / 2.0)
    phi_s = np.clip((df_all["DT"] - 47.6) / (189.0 - 47.6), 0.001, 0.50)  # Wyllie limestone sonic porosity
    df_all["SPI"] = df_all["PHI_ND"] - phi_s                              # Secondary Porosity Index
    rhoma = (df_all["RHOB"] - df_all["PHI_ND"] * 1.0) / (1.0 - df_all["PHI_ND"])
    df_all["VDOLO_log"] = np.clip((rhoma - 2.71) / (2.87 - 2.71), 0.0, 1.0)

    for col in ["GR", "RHOB", "DT"]:
        df_all[f"{col}_Roll5"] = df_all.groupby("Source_Well")[col].transform(
            lambda s: s.rolling(5, min_periods=1, center=True).mean()
        )
        df_all[f"{col}_Roll7"] = df_all.groupby("Source_Well")[col].transform(
            lambda s: s.rolling(7, min_periods=1, center=True).mean()
        )
    return df_all


# ==============================================================================
# 2. PHASE 1: K-MEANS HFU DELINEATION & THIN-SECTION RECONCILIATION
# ==============================================================================
def run_phase1_hfu(df_all, out_dir):
    """Run K-Means on log10(FZI) across physical RCAL plugs and cross-tabulate with Facie."""
    if not {"Porosity", "Permeability"}.issubset(df_all.columns):
        print("\n[INFO] 'Porosity' and/or 'Permeability' columns not present — skipping Phase 1 HFU clustering.")
        return

    df_rcal = df_all.dropna(subset=["Porosity", "Permeability"]).copy()
    df_rcal["Porosity"] = pd.to_numeric(df_rcal["Porosity"], errors="coerce")
    df_rcal["Permeability"] = pd.to_numeric(df_rcal["Permeability"], errors="coerce")
    df_rcal = df_rcal.dropna(subset=["Porosity", "Permeability"])
    if not df_rcal.empty and float(df_rcal["Porosity"].max()) <= 1.0:
        print("[INFO] Detected fractional Porosity (max <= 1.0); multiplying by 100 to convert to % for RQI/FZI.")
        df_rcal["Porosity"] = df_rcal["Porosity"] * 100.0
    df_rcal = df_rcal[(df_rcal["Porosity"] > 0) & (df_rcal["Porosity"] < 100.0) & (df_rcal["Permeability"] > 0)].copy()
    n_rcal = len(df_rcal)
    if n_rcal < 10:
        print(f"\n[INFO] Only {n_rcal} valid RCAL plug rows found — skipping Phase 1 HFU clustering.")
        return

    print("\n" + "=" * 74)
    print(f"PHASE 1: K-MEANS HFU DELINEATION (log10 FZI, n = {n_rcal} PHYSICAL RCAL PLUGS)")
    print("=" * 74)

    phi_e = df_rcal["Porosity"] / 100.0
    df_rcal["RQI"] = 0.0314 * np.sqrt(df_rcal["Permeability"] / phi_e)
    df_rcal["phi_z"] = phi_e / (1.0 - phi_e)
    df_rcal["FZI"] = df_rcal["RQI"] / df_rcal["phi_z"]
    df_rcal["log10_FZI"] = np.log10(df_rcal["FZI"])

    X_fzi = df_rcal[["log10_FZI"]].values
    k_max = min(10, n_rcal - 1)
    k_eval = []
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED)
        lbl = km.fit_predict(X_fzi)
        k_eval.append({"k": k, "WCSS": round(km.inertia_, 4), "Silhouette": round(silhouette_score(X_fzi, lbl), 4)})
    pd.DataFrame(k_eval).to_csv(os.path.join(out_dir, "Phase1_KMeans_Eval_k2_k10.csv"), index=False)

    km4 = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=SEED)
    df_rcal["c"] = km4.fit_predict(X_fzi)
    order = df_rcal.groupby("c")["FZI"].mean().sort_values().index.tolist()
    df_rcal["HFU"] = df_rcal["c"].map({o: f"HFU {i+1}" for i, o in enumerate(order)})

    hfu_tbl = df_rcal.groupby("HFU").agg(
        n=("FZI", "count"),
        Mean_Phi_pct=("Porosity", "mean"), Median_Phi_pct=("Porosity", "median"),
        Mean_k_mD=("Permeability", "mean"), Median_k_mD=("Permeability", "median"),
        Mean_RQI_um=("RQI", "mean"), Mean_FZI_um=("FZI", "mean"), Median_FZI_um=("FZI", "median"),
    ).reset_index()
    print(hfu_tbl.round(3).to_string(index=False))
    hfu_tbl.round(4).to_csv(os.path.join(out_dir, "Table3_HFU_Summary_288.csv"), index=False)

    if "Facie" not in df_rcal.columns:
        return
    df_ts = df_rcal.dropna(subset=["Facie"]).copy().reset_index(drop=True)
    if df_ts.empty:
        return

    df_ts["Facie_4"] = df_ts["Facie"].astype(str).str.strip().replace({
        "Wackestone": "Mud/Wackestone", "Mudstone/Wackestone": "Mud/Wackestone"
    })
    ct_cnt = pd.crosstab(df_ts["Facie_4"], df_ts["HFU"], margins=True)
    ct_pct = (pd.crosstab(df_ts["Facie_4"], df_ts["HFU"], normalize="columns") * 100.0).round(2)
    ct_cnt.to_csv(os.path.join(out_dir, "Table_Facies_by_HFU_Counts_106.csv"))
    ct_pct.to_csv(os.path.join(out_dir, "Table_Facies_by_HFU_ColPct_106.csv"))
    print(f"\nFacies x HFU Counts (n={len(df_ts)} Thin Sections):\n", ct_cnt.to_string())

    present = set(df_ts["Facie_4"].unique())
    facies_order = E11_FACIES_ORDER if set(E11_FACIES_ORDER).issubset(present) else sorted(present)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    sns.boxplot(data=df_ts, x="Facie_4", y="Porosity", order=facies_order, ax=axes[0], palette="Set2")
    sns.stripplot(data=df_ts, x="Facie_4", y="Porosity", order=facies_order, ax=axes[0], color="black", alpha=0.45, size=4)
    axes[0].set_title(f"(a) Core Porosity by Depositional Facies (n={len(df_ts)})", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Depositional Facies", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("RCAL Porosity (%)", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=12)

    sns.boxplot(data=df_ts, x="Facie_4", y="Permeability", order=facies_order, ax=axes[1], palette="Set2")
    sns.stripplot(data=df_ts, x="Facie_4", y="Permeability", order=facies_order, ax=axes[1], color="black", alpha=0.45, size=4)
    axes[1].set_yscale("log")
    axes[1].set_title(f"(b) Core Permeability by Depositional Facies (n={len(df_ts)})", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Depositional Facies", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("RCAL Permeability (mD, log scale)", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Fig_New_Facies_Petro_Boxplots_106.png"), dpi=300, bbox_inches="tight")
    plt.close()


# ==============================================================================
# 3. PHASE 2: SUPERVISED BENCHMARKING, SHAP, LOWO & BLOCK-SIZE SENSITIVITY
# ==============================================================================
def get_models():
    """Return fresh unfitted classifier instances matching manuscript hyperparameters."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=2, max_features="sqrt", random_state=SEED
        ),
    }
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=70, max_depth=2, learning_rate=0.05,
            min_child_weight=1, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=2.0, gamma=0.2,
            objective="multi:softprob", eval_metric="mlogloss", random_state=SEED,
        )
    models["KNN"] = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance")),
    ])
    return models


def make_depth_blocks(df_ml, block_size):
    """Assign contiguous non-overlapping depth-block group IDs per well."""
    blocks, bc = [], 0
    for _, g in df_ml.groupby("Source_Well", sort=False):
        lb = np.arange(len(g)) // block_size
        blocks.extend((lb + bc).tolist())
        bc += int(lb.max()) + 1
    return blocks


def _fit_fold_predict(clf, X_tr, y_tr, X_val):
    """Fit classifier with contiguous label remap when needed and return (train_pred, val_pred)."""
    le_sub = LabelEncoder().fit(y_tr)
    clf.fit(X_tr, le_sub.transform(y_tr))
    return le_sub.inverse_transform(clf.predict(X_tr)), le_sub.inverse_transform(clf.predict(X_val))


def run_phase2_ml(df_all, out_dir):
    """Run depth-blocked CV benchmarking, RF SHAP, LOWO, and block-size sensitivity."""
    if not all(c in df_all.columns for c in FEATURES):
        print("\n[INFO] Wireline predictor columns missing — skipping Phase 2 supervised benchmarking.")
        return
    if "Facie" not in df_all.columns or df_all["Facie"].dropna().empty:
        print("\n[INFO] No 'Facie' labels found — skipping Phase 2 supervised benchmarking.")
        return

    ensure_phase2_dependencies()

    df_ml = df_all.dropna(subset=["Facie"]).copy().reset_index(drop=True)
    df_ml["Facie_4"] = df_ml["Facie"].astype(str).str.strip().replace({
        "Wackestone": "Mud/Wackestone", "Mudstone/Wackestone": "Mud/Wackestone"
    })
    le = LabelEncoder()
    y_all = le.fit_transform(df_ml["Facie_4"])
    class_names = list(le.classes_)
    n_ts = len(df_ml)

    df_ml["Depth_Block"] = make_depth_blocks(df_ml, 5)
    min_class_count = int(pd.Series(y_all).value_counts().min())
    n_splits = min(5, int(df_ml["Depth_Block"].nunique()), min_class_count)
    if n_splits < 2:
        raise ValueError("Insufficient samples or depth blocks across classes for grouped cross-validation.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(df_ml[FEATURES], y_all, groups=df_ml["Depth_Block"]))

    # Save Supplementary Table S1: Partition Details
    part_rows = []
    for fi, (_, va_i) in enumerate(splits, 1):
        sub = df_ml.iloc[va_i]
        for w, g in sub.groupby("Source_Well"):
            row = {
                "Fold": f"Fold {fi}", "Well": w, "N": len(g),
                "Depth_Min_ft": g["Depth_ft"].min(), "Depth_Max_ft": g["Depth_ft"].max(),
            }
            vc = g["Facie_4"].value_counts().to_dict()
            for c in class_names:
                row[c] = vc.get(c, 0)
            part_rows.append(row)
    pd.DataFrame(part_rows).to_csv(os.path.join(out_dir, "Table_S1_Partition_5Fold_106.csv"), index=False)

    model_names = list(get_models().keys())
    print("\n" + "=" * 74)
    print(f"PHASE 2: {n_splits}-FOLD DEPTH-BLOCKED CV — {len(model_names)} ALGORITHMS (n = {n_ts} REAL TS)")
    print("=" * 74)

    bench_rows, cv_all_rows = [], []
    oof_store = {}
    t_crit = stats.t.ppf(0.975, df=max(n_splits - 1, 1))  # 2.7764 for df = 4

    for name in model_names:
        oof_pred = np.zeros_like(y_all)
        tr_accs, va_accs = [], []
        for fi, (tr_i, va_i) in enumerate(splits, 1):
            clf = get_models()[name]
            tr_pred, va_p = _fit_fold_predict(clf, df_ml.iloc[tr_i][FEATURES], y_all[tr_i], df_ml.iloc[va_i][FEATURES])
            tr_accs.append(accuracy_score(y_all[tr_i], tr_pred) * 100.0)
            oof_pred[va_i] = va_p
            acc_f = accuracy_score(y_all[va_i], va_p) * 100.0
            va_accs.append(acc_f)
            cv_all_rows.append({"Model": name, "Fold": f"Fold {fi}", "Val_Acc_pct": round(acc_f, 2)})

        oof_store[name] = oof_pred
        mean_tr, mean_va = float(np.mean(tr_accs)), float(np.mean(va_accs))
        sd_va = float(np.std(va_accs, ddof=1))
        ci95 = float(t_crit * sd_va / np.sqrt(n_splits))
        oof_acc = accuracy_score(y_all, oof_pred) * 100.0
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_all, oof_pred, labels=range(len(class_names)), zero_division=0
        )

        rep_df = pd.DataFrame({
            "Facies": class_names, "Precision": np.round(prec, 3),
            "Recall": np.round(rec, 3), "F1": np.round(f1, 3), "Support": sup,
        })
        rep_df.to_csv(os.path.join(out_dir, f"Table6_OOF_Report_{name.replace(' ', '_')}.csv"), index=False)
        cm_oof = confusion_matrix(y_all, oof_pred, labels=range(len(class_names)))
        pd.DataFrame(cm_oof, index=class_names, columns=class_names).to_csv(
            os.path.join(out_dir, f"CM_OOF_{name.replace(' ', '_')}.csv")
        )

        row = {
            "Model": name, "Mean_Train_Acc_pct": round(mean_tr, 2),
            "Mean_CV_Acc_pct": round(mean_va, 2), "CV_SD_pp": round(sd_va, 2), "CV_95CI_pp": round(ci95, 2),
            "Pooled_OOF_Acc_pct": round(oof_acc, 2), "Overfit_Gap_pp": round(mean_tr - mean_va, 2),
            "Macro_F1": round(float(f1.mean()), 3), "Weighted_F1": round(float(np.average(f1, weights=sup)), 3),
        }
        for i, c in enumerate(class_names):
            row[f"{c}_P"], row[f"{c}_R"], row[f"{c}_F1"] = round(prec[i], 3), round(rec[i], 3), round(f1[i], 3)
        bench_rows.append(row)

    df_bench = pd.DataFrame(bench_rows)
    print(df_bench.to_string(index=False))
    df_bench.to_csv(os.path.join(out_dir, "Table5_Benchmarking_AllModels.csv"), index=False)
    pd.DataFrame(cv_all_rows).to_csv(os.path.join(out_dir, "Table4_CV_AllModels.csv"), index=False)

    # Fit Champion (Random Forest) on all thin-section intervals -> Fig 10 & Fig 11
    rf_final = get_models()["Random Forest"]
    rf_final.fit(df_ml[FEATURES], y_all)
    joblib.dump(rf_final, os.path.join(out_dir, "E11_FINAL_4Class_Random_Forest.joblib"))
    joblib.dump(le, os.path.join(out_dir, "E11_FINAL_4Class_LabelEncoder.joblib"))

    cm_tr = confusion_matrix(y_all, rf_final.predict(df_ml[FEATURES]), labels=range(len(class_names)))
    cm_oof_rf = confusion_matrix(y_all, oof_store["Random Forest"], labels=range(len(class_names)))
    tr_full_acc = accuracy_score(y_all, rf_final.predict(df_ml[FEATURES])) * 100.0
    oof_rf_acc = accuracy_score(y_all, oof_store["Random Forest"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    sns.heatmap(cm_tr, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names, ax=axes[0], annot_kws={"size": 12})
    axes[0].set_title(f"(a) Training Fit — Random Forest (n={n_ts}, Acc={tr_full_acc:.2f}%)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Facies", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Actual Facies", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=12)

    sns.heatmap(cm_oof_rf, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axes[1], annot_kws={"size": 12})
    axes[1].set_title(f"(b) Depth-Blocked {n_splits}-Fold OOF — Random Forest (n={n_ts}, Acc={oof_rf_acc:.2f}%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Facies", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Actual Facies", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Fig10_CM_RF_FINAL.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # Global SHAP Summary (Fig 11)
    if shap is not None:
        explainer = shap.TreeExplainer(rf_final)
        sv = explainer.shap_values(df_ml[FEATURES])
        class_means = [np.abs(s).mean(axis=0) for s in sv] if isinstance(sv, list) else [np.abs(sv[:, :, i]).mean(axis=0) for i in range(len(class_names))]
        shap_df = pd.DataFrame({"Feature": FEATURES})
        for i, c in enumerate(class_names):
            shap_df[c] = class_means[i]
        shap_df["Total"] = shap_df[class_names].sum(axis=1)
        shap_df.sort_values("Total", ascending=True, inplace=True)
        shap_df.to_csv(os.path.join(out_dir, "Table_SHAP_RF_FINAL.csv"), index=False)

        colors = SHAP_COLORS if len(class_names) == 4 else sns.color_palette("Spectral", len(class_names))
        fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=300)
        left = np.zeros(len(shap_df))
        for c, col in zip(class_names, colors):
            ax.barh(shap_df["Feature"], shap_df[c], left=left, label=c, color=col)
            left += shap_df[c].values
        ax.set_xlabel("Mean |SHAP value|", fontsize=11, fontweight="bold")
        ax.set_title(f"Global SHAP Feature Importance by Facies (Random Forest, n={n_ts})", fontsize=13, fontweight="bold")
        ax.tick_params(axis="both", labelsize=10.5)
        ax.legend(title="Facies Class", fontsize=10, title_fontsize=10.5, loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "Fig11_SHAP_RF_FINAL.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # 4. Leave-One-Cored-Well-Out (LOWO) Diagnostic
    wells = df_ml["Source_Well"].unique()
    if len(wells) >= 2:
        print("\n" + "=" * 74)
        print(f"LEAVE-ONE-CORED-WELL-OUT (LOWO) DIAGNOSTIC — {len(model_names)} ALGORITHMS (n = {n_ts})")
        print("=" * 74)
        lowo_rows = []
        for test_w in wells:
            tr_m = df_ml["Source_Well"] != test_w
            te_m = df_ml["Source_Well"] == test_w
            y_tr_sub = y_all[tr_m]
            for name in model_names:
                clf = get_models()[name]
                _, p = _fit_fold_predict(clf, df_ml.loc[tr_m, FEATURES], y_tr_sub, df_ml.loc[te_m, FEATURES])
                lowo_rows.append({
                    "Model": name, "Held_Out_Well": test_w,
                    "Train_N": int(tr_m.sum()), "Test_N": int(te_m.sum()),
                    "LOWO_Acc_pct": round(accuracy_score(y_all[te_m], p) * 100.0, 2),
                    "LOWO_Macro_F1": round(f1_score(y_all[te_m], p, average="macro", zero_division=0), 3),
                })
        df_lowo = pd.DataFrame(lowo_rows)
        print(df_lowo.to_string(index=False))
        df_lowo.to_csv(os.path.join(out_dir, "Table7_LOWO_AllModels.csv"), index=False)
    else:
        print("\n[INFO] Only 1 cored well supplied — skipping Leave-One-Well-Out (LOWO).")

    # 5. CV Block-Size Sensitivity Check (block_size = 3, 5, 7)
    print("\n" + "=" * 74)
    print("CV BLOCK-SIZE SENSITIVITY CHECK (block_size = 3, 5, 7 consecutive samples)")
    print("=" * 74)
    blk_rows = []
    for bsize in [3, 5, 7]:
        blks = make_depth_blocks(df_ml, bsize)
        n_sp_b = min(5, len(set(blks)), min_class_count)
        if n_sp_b < 2:
            continue
        sp_b = list(StratifiedGroupKFold(n_splits=n_sp_b, shuffle=True, random_state=SEED).split(df_ml[FEATURES], y_all, groups=blks))
        for name in model_names:
            oof_b = np.zeros_like(y_all)
            accs_b = []
            for tr_i, va_i in sp_b:
                clf = get_models()[name]
                _, p = _fit_fold_predict(clf, df_ml.iloc[tr_i][FEATURES], y_all[tr_i], df_ml.iloc[va_i][FEATURES])
                oof_b[va_i] = p
                accs_b.append(accuracy_score(y_all[va_i], p) * 100.0)
            blk_rows.append({
                "Block_Size": bsize, "Model": name,
                "Mean_CV_Acc_pct": round(float(np.mean(accs_b)), 2),
                "Pooled_OOF_Acc_pct": round(accuracy_score(y_all, oof_b) * 100.0, 2),
                "Macro_F1": round(f1_score(y_all, oof_b, average="macro", zero_division=0), 3),
            })
    df_blk = pd.DataFrame(blk_rows)
    print(df_blk.to_string(index=False))
    df_blk.to_csv(os.path.join(out_dir, "Table_S2_BlockSize_Sensitivity.csv"), index=False)


def main():
    args = parse_cli_args()
    input_dir, out_dir = resolve_default_dirs(args)
    interactive = is_interactive(args)

    raw_frames, is_demo = load_well_dataframes(args, input_dir)
    if not args.out_dir and not os.getenv("E11_OUT_DIR"):
        if is_demo:
            out_dir = os.path.join(get_base_dir(), "outputs_demo")
        elif args.wells or (not try_find_e11_files(input_dir)):
            out_dir = os.path.join(get_base_dir(), "outputs_user")
        os.makedirs(out_dir, exist_ok=True)
    df_all = prepare_features(raw_frames, interactive=interactive)
    run_phase1_hfu(df_all, out_dir)
    run_phase2_ml(df_all, out_dir)
    print("\nALL MASTER OUTPUTS SAVED TO:", out_dir)


if __name__ == "__main__":
    main()
