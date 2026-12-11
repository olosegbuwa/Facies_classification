# ==============================================================================
# E11 CARBONATE RESERVOIR CHARACTERIZATION — MASTER REPRODUCIBLE CODE (R2 FINAL)
# ==============================================================================
# Covers ALL phases & algorithms reported in the revised Energy Geoscience paper:
#   Phase 1: Unsupervised K-Means HFU Delineation on log10(FZI) (n = 288 RCAL)
#            + 106 Thin-Section Facies x HFU Reconciliation & phi-k Boxplots.
#   Phase 2: Supervised 4-Class Electro-Facies Benchmarking strictly on the
#            n = 106 Thin-Section-Verified Intervals (ZERO ML-imputed labels)
#            using 15 deterministic wireline-log + stratigraphic features:
#              - Random Forest (Selected: max_depth=4, min_samples_leaf=2)
#              - XGBoost       (max_depth=2, n_estimators=70, reg_lambda=2.0)
#              - KNN           (StandardScaler + k=7, distance-weighted)
#            Evaluated via 5-Fold Depth-Blocked StratifiedGroupKFold (block=5),
#            Student-t 95% CI, Synchronized Confusion Matrices, Global SHAP,
#            and Leave-One-Cored-Well-Out (LOWO) Cross-Well Diagnostics.
#
# Deterministic seed = 42. All tables & figures come from this single run.
# ==============================================================================

import os
import hashlib
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, silhouette_score, f1_score
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

try:
    import shap
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])
    import shap

# ==============================================================================
# 0. ENVIRONMENT & PATHS (AUTO-DETECT GOOGLE COLAB OR LOCAL PYTHON)
# ==============================================================================
try:
    from google.colab import drive
    drive.mount("/content/drive")
    INPUT_FOLDER = "/content/drive/MyDrive/"
    OUT_DIR = "/content/drive/MyDrive/Facies excel NEW/Revision_R2_MASTER_OUTPUTS/"
except ImportError:
    INPUT_FOLDER = os.getenv("E11_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    OUT_DIR = os.getenv("E11_OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
os.makedirs(OUT_DIR, exist_ok=True)

def find_file(candidates):
    for c in candidates:
        p = os.path.join(INPUT_FOLDER, c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"None of {candidates} found in {INPUT_FOLDER}.")

aa_path = find_file(["well_AA Facie.xlsx", "Facies excel NEW/well_AA Facie.xlsx", "well_AA.xlsx"])
bb_path = find_file(["well_BB Facie.xlsx", "Facies excel NEW/well_BB Facie.xlsx", "well_BB.xlsx"])

SEED = 42
np.random.seed(SEED)

# ==============================================================================
# 1. DATA LOADING, CHECKSUMS, PREPROCESSING & 15 CARBONATE-PHYSICS FEATURES
# ==============================================================================
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

print(f"Frozen Workbook AA: {aa_path} (SHA256: {sha256_file(aa_path)})")
print(f"Frozen Workbook BB: {bb_path} (SHA256: {sha256_file(bb_path)})")

# Exact Petrel Well-Top Horizon Depths (ft MD) for consistent stratigraphic datum
HORIZONS_MD = {
    "E11-2 (AA)": (5587.29, 6722.12),  # Top-C, Base-C (ft MD)
    "E11-3 (BB)": (5499.19, 6542.88),  # Top-C, Base-C (ft MD)
}

df_aa = pd.read_excel(aa_path); df_aa["Source_Well"] = "E11-2 (AA)"
df_bb = pd.read_excel(bb_path); df_bb["Source_Well"] = "E11-3 (BB)"

for d in (df_aa, df_bb):
    wname = d["Source_Well"].iloc[0]
    top_c, base_c = HORIZONS_MD[wname]
    d["Depth_ft"] = d["Core Depth"] if "Core Depth" in d.columns else d["Depth"]
    d.sort_values("Depth_ft", inplace=True)
    d.reset_index(drop=True, inplace=True)
    for col in ["GR", "RES", "RHOB", "NPHI", "DT"]:
        n_miss = int(d[col].isna().sum())
        if n_miss > 0:
            print(f"Linearly interpolated {n_miss} missing {col} values in {wname}")
            d[col] = d[col].interpolate(method="linear", limit_direction="both")
    # Consistent mapped-horizon normalized stratigraphic depth [0 = Top-C, 1 = Base-C]
    d["Norm_Depth"] = np.clip((d["Depth_ft"] - top_c) / (base_c - top_c), 0.0, 1.0)

df_all = pd.concat([df_aa, df_bb], ignore_index=True)
df_all.sort_values(["Source_Well", "Depth_ft"], inplace=True)
df_all.reset_index(drop=True, inplace=True)

# 15 Deterministic Wireline-Log & Stratigraphic Features (computable in all 9 wells)
df_all["Log_RES"] = np.log10(df_all["RES"].clip(lower=1e-3))
phi_d = np.clip((2.71 - df_all["RHOB"]) / (2.71 - 1.0), 0.001, 0.50)
df_all["PHI_ND"] = np.sqrt((df_all["NPHI"].clip(0.001, 0.50) ** 2 + phi_d ** 2) / 2.0)
phi_s = np.clip((df_all["DT"] - 47.6) / (189.0 - 47.6), 0.001, 0.50)  # Wyllie limestone sonic porosity
df_all["SPI"] = df_all["PHI_ND"] - phi_s                              # Secondary Porosity Index
rhoma = (df_all["RHOB"] - df_all["PHI_ND"] * 1.0) / (1.0 - df_all["PHI_ND"])
df_all["VDOLO_log"] = np.clip((rhoma - 2.71) / (2.87 - 2.71), 0.0, 1.0)

for col in ["GR", "RHOB", "DT"]:
    df_all[f"{col}_Roll5"] = df_all.groupby("Source_Well")[col].transform(lambda s: s.rolling(5, min_periods=1, center=True).mean())
    df_all[f"{col}_Roll7"] = df_all.groupby("Source_Well")[col].transform(lambda s: s.rolling(7, min_periods=1, center=True).mean())

FEATURES = [
    "GR", "Log_RES", "RHOB", "NPHI", "DT",
    "PHI_ND", "SPI", "VDOLO_log",
    "GR_Roll5", "RHOB_Roll5", "DT_Roll5",
    "GR_Roll7", "RHOB_Roll7", "DT_Roll7",
    "Norm_Depth"
]

# ==============================================================================
# 2. PHASE 1: HFU CLUSTERING (n = 288 RCAL) & 106 THIN-SECTION RECONCILIATION
# ==============================================================================
print("\n" + "=" * 74)
print("PHASE 1: K-MEANS HFU DELINEATION (log10 FZI, n = 288 PHYSICAL RCAL PLUGS)")
print("=" * 74)

df_rcal = df_all.dropna(subset=["Porosity", "Permeability"]).copy()
df_rcal = df_rcal[(df_rcal["Porosity"] > 0) & (df_rcal["Permeability"] > 0)].copy()

phi_e = df_rcal["Porosity"] / 100.0
df_rcal["RQI"] = 0.0314 * np.sqrt(df_rcal["Permeability"] / phi_e)
df_rcal["phi_z"] = phi_e / (1.0 - phi_e)
df_rcal["FZI"] = df_rcal["RQI"] / df_rcal["phi_z"]
df_rcal["log10_FZI"] = np.log10(df_rcal["FZI"])

X_fzi = df_rcal[["log10_FZI"]].values
k_eval = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=SEED)
    lbl = km.fit_predict(X_fzi)
    k_eval.append({"k": k, "WCSS": round(km.inertia_, 4), "Silhouette": round(silhouette_score(X_fzi, lbl), 4)})
pd.DataFrame(k_eval).to_csv(os.path.join(OUT_DIR, "Phase1_KMeans_Eval_k2_k10.csv"), index=False)

km4 = KMeans(n_clusters=4, init="k-means++", n_init=20, random_state=SEED)
df_rcal["c"] = km4.fit_predict(X_fzi)
order = df_rcal.groupby("c")["FZI"].mean().sort_values().index.tolist()
df_rcal["HFU"] = df_rcal["c"].map({o: f"HFU {i+1}" for i, o in enumerate(order)})

hfu_tbl = df_rcal.groupby("HFU").agg(
    n=("FZI", "count"),
    Mean_Phi_pct=("Porosity", "mean"), Median_Phi_pct=("Porosity", "median"),
    Mean_k_mD=("Permeability", "mean"), Median_k_mD=("Permeability", "median"),
    Mean_RQI_um=("RQI", "mean"), Mean_FZI_um=("FZI", "mean"), Median_FZI_um=("FZI", "median")
).reset_index()
print(hfu_tbl.round(3).to_string(index=False))
hfu_tbl.round(4).to_csv(os.path.join(OUT_DIR, "Table3_HFU_Summary_288.csv"), index=False)

# Strictly thin-section-verified subset (n = 106)
df_ts = df_rcal.dropna(subset=["Facie"]).copy().reset_index(drop=True)
df_ts["Facie_4"] = df_ts["Facie"].astype(str).str.strip().replace({
    "Wackestone": "Mud/Wackestone", "Mudstone/Wackestone": "Mud/Wackestone"
})

ct_cnt = pd.crosstab(df_ts["Facie_4"], df_ts["HFU"], margins=True)
ct_pct = (pd.crosstab(df_ts["Facie_4"], df_ts["HFU"], normalize="columns") * 100.0).round(2)
ct_cnt.to_csv(os.path.join(OUT_DIR, "Table_Facies_by_HFU_Counts_106.csv"))
ct_pct.to_csv(os.path.join(OUT_DIR, "Table_Facies_by_HFU_ColPct_106.csv"))
print("\nFacies x HFU Counts (n=106 Thin Sections):\n", ct_cnt.to_string())

# Per-Facies Porosity & Permeability Boxplots (R1-M1)
facies_order = ["Floatstone", "Grainstone", "Packstone", "Mud/Wackestone"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
sns.boxplot(data=df_ts, x="Facie_4", y="Porosity", order=facies_order, ax=axes[0], palette="Set2")
sns.stripplot(data=df_ts, x="Facie_4", y="Porosity", order=facies_order, ax=axes[0], color="black", alpha=0.45, size=4)
axes[0].set_title("(a) Core Porosity by Depositional Facies (n=106)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Depositional Facies", fontsize=11, fontweight="bold")
axes[0].set_ylabel("RCAL Porosity (%)", fontsize=11, fontweight="bold")
axes[0].tick_params(axis="x", rotation=12)

sns.boxplot(data=df_ts, x="Facie_4", y="Permeability", order=facies_order, ax=axes[1], palette="Set2")
sns.stripplot(data=df_ts, x="Facie_4", y="Permeability", order=facies_order, ax=axes[1], color="black", alpha=0.45, size=4)
axes[1].set_yscale("log")
axes[1].set_title("(b) Core Permeability by Depositional Facies (n=106)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Depositional Facies", fontsize=11, fontweight="bold")
axes[1].set_ylabel("RCAL Permeability (mD, log scale)", fontsize=11, fontweight="bold")
axes[1].tick_params(axis="x", rotation=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Fig_New_Facies_Petro_Boxplots_106.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# 3. PHASE 2: SUPERVISED 4-CLASS BENCHMARKING (n = 106 THIN SECTIONS ONLY)
# ==============================================================================
df_ml = df_all.dropna(subset=["Facie"]).copy().reset_index(drop=True)
df_ml["Facie_4"] = df_ml["Facie"].astype(str).str.strip().replace({
    "Wackestone": "Mud/Wackestone", "Mudstone/Wackestone": "Mud/Wackestone"
})
le = LabelEncoder()
y_all = le.fit_transform(df_ml["Facie_4"])
CLASS_NAMES = list(le.classes_)

# Contiguous depth blocks (block size = 5 consecutive thin-section samples per well)
blocks, bc = [], 0
for w, g in df_ml.groupby("Source_Well", sort=False):
    lb = np.arange(len(g)) // 5
    blocks.extend((lb + bc).tolist())
    bc += int(lb.max()) + 1
df_ml["Depth_Block"] = blocks

def get_models():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=2, max_features="sqrt", random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=70, max_depth=2, learning_rate=0.05,
            min_child_weight=1, subsample=0.8, colsample_bytree=0.7,
            reg_lambda=2.0, gamma=0.2,
            objective="multi:softprob", eval_metric="mlogloss", random_state=SEED
        ),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance"))
        ])
    }

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
splits = list(sgkf.split(df_ml[FEATURES], y_all, groups=df_ml["Depth_Block"]))

# Save exact Supplementary Table S1: Partition Details (R1-M3)
part_rows = []
for fi, (tr_i, va_i) in enumerate(splits, 1):
    sub = df_ml.iloc[va_i]
    for w, g in sub.groupby("Source_Well"):
        row = {"Fold": f"Fold {fi}", "Well": w, "N": len(g),
               "Depth_Min_ft": g["Depth_ft"].min(), "Depth_Max_ft": g["Depth_ft"].max()}
        vc = g["Facie_4"].value_counts().to_dict()
        for c in CLASS_NAMES:
            row[c] = vc.get(c, 0)
        part_rows.append(row)
pd.DataFrame(part_rows).to_csv(os.path.join(OUT_DIR, "Table_S1_Partition_5Fold_106.csv"), index=False)

print("\n" + "=" * 74)
print("PHASE 2: 5-FOLD DEPTH-BLOCKED CV — ALL 3 ALGORITHMS (n = 106 REAL TS)")
print("=" * 74)

bench_rows, cv_all_rows = [], []
oof_store = {}
t_crit = stats.t.ppf(0.975, df=4)  # 2.7764 for df = 4

for name in ["Random Forest", "XGBoost", "KNN"]:
    oof_pred = np.zeros_like(y_all)
    tr_accs, va_accs = [], []
    for fi, (tr_i, va_i) in enumerate(splits, 1):
        clf = get_models()[name]
        clf.fit(df_ml.iloc[tr_i][FEATURES], y_all[tr_i])
        tr_accs.append(accuracy_score(y_all[tr_i], clf.predict(df_ml.iloc[tr_i][FEATURES])) * 100.0)
        va_p = clf.predict(df_ml.iloc[va_i][FEATURES])
        oof_pred[va_i] = va_p
        acc_f = accuracy_score(y_all[va_i], va_p) * 100.0
        va_accs.append(acc_f)
        cv_all_rows.append({"Model": name, "Fold": f"Fold {fi}", "Val_Acc_pct": round(acc_f, 2)})

    oof_store[name] = oof_pred
    mean_tr, mean_va = float(np.mean(tr_accs)), float(np.mean(va_accs))
    sd_va = float(np.std(va_accs, ddof=1))
    ci95 = float(t_crit * sd_va / np.sqrt(5))
    oof_acc = accuracy_score(y_all, oof_pred) * 100.0
    prec, rec, f1, sup = precision_recall_fscore_support(y_all, oof_pred, labels=range(len(CLASS_NAMES)), zero_division=0)

    # Save per-model OOF report & confusion matrix CSV
    rep_df = pd.DataFrame({"Facies": CLASS_NAMES, "Precision": np.round(prec, 3), "Recall": np.round(rec, 3), "F1": np.round(f1, 3), "Support": sup})
    rep_df.to_csv(os.path.join(OUT_DIR, f"Table6_OOF_Report_{name.replace(' ','_')}.csv"), index=False)
    cm_oof = confusion_matrix(y_all, oof_pred, labels=range(len(CLASS_NAMES)))
    pd.DataFrame(cm_oof, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(os.path.join(OUT_DIR, f"CM_OOF_{name.replace(' ','_')}.csv"))

    row = {
        "Model": name, "Mean_Train_Acc_pct": round(mean_tr, 2),
        "Mean_CV_Acc_pct": round(mean_va, 2), "CV_SD_pp": round(sd_va, 2), "CV_95CI_pp": round(ci95, 2),
        "Pooled_OOF_Acc_pct": round(oof_acc, 2), "Overfit_Gap_pp": round(mean_tr - mean_va, 2),
        "Macro_F1": round(float(f1.mean()), 3), "Weighted_F1": round(float(np.average(f1, weights=sup)), 3),
    }
    for i, c in enumerate(CLASS_NAMES):
        row[f"{c}_P"], row[f"{c}_R"], row[f"{c}_F1"] = round(prec[i], 3), round(rec[i], 3), round(f1[i], 3)
    bench_rows.append(row)

df_bench = pd.DataFrame(bench_rows)
print(df_bench.to_string(index=False))
df_bench.to_csv(os.path.join(OUT_DIR, "Table5_Benchmarking_AllModels.csv"), index=False)
pd.DataFrame(cv_all_rows).to_csv(os.path.join(OUT_DIR, "Table4_CV_AllModels.csv"), index=False)

# Fit Champion (Random Forest) on all 106 thin sections -> Save model, Fig 10 & Fig 11
rf_final = get_models()["Random Forest"]
rf_final.fit(df_ml[FEATURES], y_all)
joblib.dump(rf_final, os.path.join(OUT_DIR, "E11_FINAL_4Class_Random_Forest.joblib"))
joblib.dump(le, os.path.join(OUT_DIR, "E11_FINAL_4Class_LabelEncoder.joblib"))

cm_tr = confusion_matrix(y_all, rf_final.predict(df_ml[FEATURES]), labels=range(len(CLASS_NAMES)))
cm_oof_rf = confusion_matrix(y_all, oof_store["Random Forest"], labels=range(len(CLASS_NAMES)))
tr_full_acc = accuracy_score(y_all, rf_final.predict(df_ml[FEATURES])) * 100.0
oof_rf_acc = accuracy_score(y_all, oof_store["Random Forest"]) * 100.0

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
sns.heatmap(cm_tr, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0], annot_kws={"size": 12})
axes[0].set_title(f"(a) Training Fit — Random Forest (n=106, Acc={tr_full_acc:.2f}%)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Predicted Facies", fontsize=11, fontweight="bold")
axes[0].set_ylabel("Actual Facies", fontsize=11, fontweight="bold")
axes[0].tick_params(axis="x", rotation=12)

sns.heatmap(cm_oof_rf, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1], annot_kws={"size": 12})
axes[1].set_title(f"(b) Depth-Blocked 5-Fold OOF — Random Forest (n=106, Acc={oof_rf_acc:.2f}%)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Predicted Facies", fontsize=11, fontweight="bold")
axes[1].set_ylabel("Actual Facies", fontsize=11, fontweight="bold")
axes[1].tick_params(axis="x", rotation=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Fig10_CM_RF_FINAL.png"), dpi=300, bbox_inches="tight")
plt.close()

# Global SHAP Summary (Fig 11)
explainer = shap.TreeExplainer(rf_final)
sv = explainer.shap_values(df_ml[FEATURES])
class_means = [np.abs(s).mean(axis=0) for s in sv] if isinstance(sv, list) else [np.abs(sv[:, :, i]).mean(axis=0) for i in range(len(CLASS_NAMES))]
shap_df = pd.DataFrame({"Feature": FEATURES})
for i, c in enumerate(CLASS_NAMES):
    shap_df[c] = class_means[i]
shap_df["Total"] = shap_df[CLASS_NAMES].sum(axis=1)
shap_df.sort_values("Total", ascending=True, inplace=True)
shap_df.to_csv(os.path.join(OUT_DIR, "Table_SHAP_RF_FINAL.csv"), index=False)

fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=300)
left = np.zeros(len(shap_df))
for c, col in zip(CLASS_NAMES, ["#2b83ba", "#abdda4", "#fdae61", "#d7191c"]):
    ax.barh(shap_df["Feature"], shap_df[c], left=left, label=c, color=col)
    left += shap_df[c].values
ax.set_xlabel("Mean |SHAP value|", fontsize=11, fontweight="bold")
ax.set_title("Global SHAP Feature Importance by Facies (Random Forest, n=106)", fontsize=13, fontweight="bold")
ax.tick_params(axis="both", labelsize=10.5)
ax.legend(title="Facies Class", fontsize=10, title_fontsize=10.5, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Fig11_SHAP_RF_FINAL.png"), dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# 4. LEAVE-ONE-CORED-WELL-OUT (LOWO) DIAGNOSTIC — ALL 3 ALGORITHMS (R1-M3)
# ==============================================================================
print("\n" + "=" * 74)
print("LEAVE-ONE-CORED-WELL-OUT (LOWO) DIAGNOSTIC — ALL 3 ALGORITHMS (n = 106)")
print("=" * 74)
lowo_rows = []
for test_w in df_ml["Source_Well"].unique():
    tr_m = df_ml["Source_Well"] != test_w
    te_m = df_ml["Source_Well"] == test_w
    for name in ["Random Forest", "XGBoost", "KNN"]:
        clf = get_models()[name]
        clf.fit(df_ml.loc[tr_m, FEATURES], y_all[tr_m])
        p = clf.predict(df_ml.loc[te_m, FEATURES])
        lowo_rows.append({
            "Model": name, "Held_Out_Well": test_w,
            "Train_N": int(tr_m.sum()), "Test_N": int(te_m.sum()),
            "LOWO_Acc_pct": round(accuracy_score(y_all[te_m], p) * 100.0, 2),
            "LOWO_Macro_F1": round(f1_score(y_all[te_m], p, average="macro", zero_division=0), 3)
        })
df_lowo = pd.DataFrame(lowo_rows)
print(df_lowo.to_string(index=False))
df_lowo.to_csv(os.path.join(OUT_DIR, "Table7_LOWO_AllModels.csv"), index=False)

# ==============================================================================
# 5. CV BLOCK-SIZE SENSITIVITY CHECK (SAFEGUARD #3: block_size = 3, 5, 7)
# ==============================================================================
print("\n" + "=" * 74)
print("CV BLOCK-SIZE SENSITIVITY CHECK (block_size = 3, 5, 7 consecutive samples)")
print("=" * 74)
blk_rows = []
for bsize in [3, 5, 7]:
    blks, bc_i = [], 0
    for w, g in df_ml.groupby("Source_Well", sort=False):
        lb = np.arange(len(g)) // bsize
        blks.extend((lb + bc_i).tolist())
        bc_i += int(lb.max()) + 1
    sp_b = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df_ml[FEATURES], y_all, groups=blks))
    for name in ["Random Forest", "XGBoost", "KNN"]:
        oof_b = np.zeros_like(y_all); accs_b = []
        for tr_i, va_i in sp_b:
            clf = get_models()[name]
            clf.fit(df_ml.iloc[tr_i][FEATURES], y_all[tr_i])
            p = clf.predict(df_ml.iloc[va_i][FEATURES]); oof_b[va_i] = p
            accs_b.append(accuracy_score(y_all[va_i], p) * 100.0)
        blk_rows.append({
            "Block_Size": bsize, "Model": name,
            "Mean_CV_Acc_pct": round(float(np.mean(accs_b)), 2),
            "Pooled_OOF_Acc_pct": round(accuracy_score(y_all, oof_b) * 100.0, 2),
            "Macro_F1": round(f1_score(y_all, oof_b, average="macro", zero_division=0), 3)
        })
df_blk = pd.DataFrame(blk_rows)
print(df_blk.to_string(index=False))
df_blk.to_csv(os.path.join(OUT_DIR, "Table_S2_BlockSize_Sensitivity.csv"), index=False)

print("\nALL MASTER OUTPUTS SAVED TO:", OUT_DIR)
