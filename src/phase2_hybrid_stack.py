"""
phase2_hybrid_stack.py — DSP-only XGBoost training pipeline.

Reads features.csv (28 DSP features), trains XGBoost with class-balanced
weights, computes Youden-J threshold on OOF predictions, and saves
artifacts for main.py.
"""
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix, roc_curve,
)
from xgboost import XGBClassifier

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root

FEATURES_CSV = os.path.join(BASE_DIR, "features.csv")

# Save hybrid artifacts (all go to project root alongside main.py)
HYBRID_SCALER_PATH = os.path.join(BASE_DIR, "hybrid_scaler.pkl")
HYBRID_MODEL_PATH = os.path.join(BASE_DIR, "hybrid_logreg.pkl")
HYBRID_COLS_PATH = os.path.join(BASE_DIR, "hybrid_feature_cols.pkl")
HYBRID_THRESHOLD_PATH = os.path.join(BASE_DIR, "hybrid_threshold.pkl")

N_FOLDS = 5
SEED = 42
ENSEMBLE_SEEDS = [42, 123, 777, 2024, 999]
SENSITIVITY_BIAS = 0.0  # pure Youden-J — optimal for balanced (50/50) test set


# ----------------------------
# Main
# ----------------------------
def main():
    # 1. Load features
    df = pd.read_csv(FEATURES_CSV)

    required = {"label", "filename"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"features.csv must contain {required}. Found: {df.columns.tolist()}"
        )

    # 2. Prepare feature matrix
    feature_cols = [c for c in df.columns if c not in ["label", "filename"]]
    X = df[feature_cols].values
    y = df["label"].values

    print(f"Features: {len(feature_cols)}, Samples: {len(y)}")
    print(f"Class balance: {int((y == 0).sum())} neg / {int((y == 1).sum())} pos")
    print(f"Feature columns: {feature_cols}")

    # 3. Train XGBoost (balanced via scale_pos_weight)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv_strat = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    spw = n_neg / n_pos if n_pos > 0 else 1.0

    # --- Feature pruning: drop zero-importance features ---
    print("\n--- Initial fit for feature selection ---")
    clf_init = XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=spw, reg_alpha=0.1, reg_lambda=1.0,
        random_state=SEED, n_jobs=-1, eval_metric="logloss",
    )
    clf_init.fit(X_scaled, y)
    imp = clf_init.feature_importances_
    keep_mask = imp > 0  # drop zero-importance features only
    n_kept = int(keep_mask.sum())
    dropped = [feature_cols[i] for i in range(len(feature_cols)) if not keep_mask[i]]
    print(f"Dropping {len(dropped)} zero-importance features: {dropped}")
    feature_cols = [feature_cols[i] for i in range(len(feature_cols)) if keep_mask[i]]
    print(f"Kept {n_kept} features: {feature_cols}")

    # Refit scaler on pruned features only
    X_pruned = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pruned)

    cv_strat = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # --- Train 5-model XGBoost ensemble ---
    xgb_params = dict(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=spw,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        eval_metric="logloss",
    )

    print(f"\n--- Training {len(ENSEMBLE_SEEDS)}-model ensemble ---")
    ensemble_models = []
    oof_probs_all = np.zeros(len(y), dtype=np.float64)

    for seed in ENSEMBLE_SEEDS:
        clf = XGBClassifier(**xgb_params, random_state=seed)
        clf.fit(X_scaled, y)
        ensemble_models.append(clf)

        cv_s = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        oof_p = cross_val_predict(
            clf, X_scaled, y, cv=cv_s, method="predict_proba",
        )[:, 1]
        oof_probs_all += oof_p
        auc_s = roc_auc_score(y, oof_p)
        print(f"  Seed {seed}: OOF AUC = {auc_s:.4f}")

    oof_probs = oof_probs_all / len(ENSEMBLE_SEEDS)
    oof_auc = roc_auc_score(y, oof_probs)
    print(f"  Ensemble OOF AUC = {oof_auc:.4f}")

    # 4. Compute Youden-J threshold on averaged OOF predictions
    fpr_t, tpr_t, thresholds_t = roc_curve(y, oof_probs)
    j_scores = tpr_t - fpr_t
    best_j_idx = int(np.argmax(j_scores))
    youden_threshold = float(thresholds_t[best_j_idx])
    best_threshold = youden_threshold - SENSITIVITY_BIAS

    # 5. Evaluate with Youden-J threshold
    y_pred = (oof_probs >= best_threshold).astype(int)

    print("\n ENSEMBLE RESULTS (OOF, Youden-J)")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"TPR={tpr_t[best_j_idx]:.3f}, FPR={fpr_t[best_j_idx]:.3f}")
    print("OOF ROC AUC:", oof_auc)
    print("Confusion Matrix:\n", confusion_matrix(y, y_pred))
    print("\nClassification Report:\n",
          classification_report(y, y_pred, zero_division=0))

    # Feature importance (average across ensemble)
    print("\n--- Ensemble-Averaged Feature Importances ---")
    avg_imp = np.mean([m.feature_importances_ for m in ensemble_models], axis=0)
    sorted_idx = np.argsort(avg_imp)[::-1]
    for i in sorted_idx:
        print(f"  {feature_cols[i]:35s}  {avg_imp[i]:.4f}")

    # 6. Save all artifacts (model is now a list)
    joblib.dump(scaler, HYBRID_SCALER_PATH)
    joblib.dump(ensemble_models, HYBRID_MODEL_PATH)
    joblib.dump(feature_cols, HYBRID_COLS_PATH)
    joblib.dump(best_threshold, HYBRID_THRESHOLD_PATH)

    print(f"\nSaved {len(ensemble_models)} models to {HYBRID_MODEL_PATH}")
    print(f"Saved: {HYBRID_SCALER_PATH}, {HYBRID_COLS_PATH}, {HYBRID_THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
