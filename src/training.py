import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from loader import SpectrumDataLoader
from features import extract_features

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATASET_ROOT = os.path.join(BASE_DIR, "competition_dataset", "kdoke@hamilton.edu")

CSV_PATH = os.path.join(DATASET_ROOT, "VLA_brutal", "groundtruth.csv")
DATA_DIRS = [
    os.path.join(DATASET_ROOT, "trainingData"),
    os.path.join(DATASET_ROOT, "VLA_brutal"),
]

FEATURES_CSV = os.path.join(BASE_DIR, "features.csv")

# ----------------------------
# Feature Extraction
# ----------------------------

def build_feature_table() -> pd.DataFrame:
    loader = SpectrumDataLoader(csv_path=CSV_PATH, search_dirs=DATA_DIRS)
    metadata = loader.load_metadata()

    rows = []
    valid_idx = metadata[metadata["exists"]].index

    for idx in valid_idx:
        iq, label, fname = loader.get_sample(idx)
        feats = extract_features(iq)
        feats["label"] = label
        feats["filename"] = fname
        rows.append(feats)

    df = pd.DataFrame(rows)

    # Ensure consistent columns exist
    required = {
        "energy", "spectral_flatness", "mean_psd", "max_psd",
        "peak_to_mean_ratio", "amplitude_kurtosis", "autocorrelation_peak",
        "subband_energy_variance", "spectral_entropy",
        "papr", "psd_kurtosis", "subband_energy_max_ratio",
        "bandwidth_occupancy", "spectral_rolloff", "psd_skewness",
        "amplitude_std", "phase_std", "spectral_centroid",
        "spectral_bandwidth", "zero_crossing_rate", "crest_factor",
        "spectral_edge_density",
        # Round-4 features
        "energy_normalized_coherence", "spectral_peak_sharpness",
        "temporal_energy_variance", "psd_iqr",
        "subband_spectral_flatness_std", "cyclic_autocorrelation_score",
        # Round-5 features (spectrum sensing)
        "eigenvalue_ratio_mme", "anderson_darling_stat",
        "spectral_kurtosis_max",
        # Round-6 features (multi-resolution + log-domain)
        "eigenvalue_ratio_mme_large", "eigenvalue_ratio_mme_mid",
        "cyclic_autocorrelation_log",
        # Round-7: Hi-res PSD
        "hires_spectral_flatness", "hires_spectral_entropy",
        # Round-8: PSD similarity
        "psd_similarity_mean", "psd_similarity_min",
        "label", "filename",
    }
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Feature table missing columns: {missing}")

    df.to_csv(FEATURES_CSV, index=False)
    print(f" Saved feature table: {FEATURES_CSV} ({len(df)} rows)")
    return df

# ----------------------------
# Plots
# ----------------------------

def plot_energy_vs_flatness(df: pd.DataFrame):
    active = df[df["label"] == 1]
    noise = df[df["label"] == 0]

    plt.figure(figsize=(8, 6))
    plt.scatter(noise["energy"], noise["spectral_flatness"], alpha=0.7, label="Noise (0)")
    plt.scatter(active["energy"], active["spectral_flatness"], alpha=0.7, label="Active (1)")
    plt.xlabel("Signal Energy")
    plt.ylabel("Spectral Flatness")
    plt.title("Energy vs Spectral Flatness (Active vs Noise)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "energy_vs_flatness.png"), dpi=300)
    plt.show()
    print(" Saved energy_vs_flatness.png")

def plot_roc(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Phase-1 Tuned Random Forest)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "roc_curve.png"), dpi=300)
    plt.show()
    print(" Saved roc_curve.png")

# ----------------------------
# Training
# ----------------------------

def train_model(df: pd.DataFrame):
    feature_cols = [c for c in df.columns if c not in ("label", "filename")]
    X = df[feature_cols]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Tune RandomForest via GridSearchCV
    print("\n--- Tuning RandomForest via GridSearchCV ---")
    rf_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 6, None],
        "min_samples_leaf": [5, 10, 15],
        "min_samples_split": [5, 10, 15],
    }
    rf_base = RandomForestClassifier(
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_search = GridSearchCV(
        estimator=rf_base,
        param_grid=rf_param_grid,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    rf_search.fit(X_train_s, y_train)
    print(f"Best RF params: {rf_search.best_params_}")
    print(f"Best RF CV AUC: {rf_search.best_score_:.4f}")

    model = rf_search.best_estimator_
    model.set_params(oob_score=True)
    model.fit(X_train_s, y_train)  # refit with oob_score enabled

    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]

    print("\n PHASE-1 MODEL RESULTS (Tuned RF)")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Feature importance diagnostic
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print("\nRandom Forest Feature Importances:")
    for i in sorted_idx:
        print(f"  {feature_cols[i]:30s}  {importances[i]:.4f}")
    if hasattr(model, 'oob_score_'):
        print(f"\nOOB Score: {model.oob_score_:.4f}")

    joblib.dump(model, os.path.join(BASE_DIR, "phase1_logreg.pkl"))
    joblib.dump(scaler, os.path.join(BASE_DIR, "phase1_scaler.pkl"))
    print(" Saved phase1_logreg.pkl and phase1_scaler.pkl")

    return y_test, y_prob

# ----------------------------
# Main
# ----------------------------

if __name__ == "__main__":
    if not os.path.exists(FEATURES_CSV):
        df = build_feature_table()
    else:
        df = pd.read_csv(FEATURES_CSV)
        print(f" Loaded existing {FEATURES_CSV} ({len(df)} rows)")

        # If old CSV has wrong flatness column, fix it once
        if "flatness" in df.columns and "spectral_flatness" not in df.columns:
            df = df.rename(columns={"flatness": "spectral_flatness"})
            df.to_csv(FEATURES_CSV, index=False)
            print("🔧 Renamed flatness -> spectral_flatness in features.csv")

    plot_energy_vs_flatness(df)
    y_test, y_prob = train_model(df)
    plot_roc(y_test, y_prob)
