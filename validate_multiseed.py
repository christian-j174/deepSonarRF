"""
Quick multi-seed validation of the DSP-only hybrid pipeline.
Runs XGBoost cross_val_predict with multiple seeds to confirm AUC stability.
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, roc_curve
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_CSV = os.path.join(BASE_DIR, "features.csv")


def run_validation(seeds=[42, 123, 777]):
    df = pd.read_csv(FEATURES_CSV)

    feature_cols = [c for c in df.columns if c not in ["label", "filename"]]
    X = df[feature_cols].values
    y = df["label"].values

    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    spw = n_neg / n_pos if n_pos > 0 else 1.0

    print(f"Features: {len(feature_cols)}, Samples: {len(y)}")
    print(f"Class balance: {n_neg} neg / {n_pos} pos")
    print(f"\n{'='*60}")
    print(f"  MULTI-SEED VALIDATION ({len(seeds)} seeds)")
    print(f"{'='*60}")

    aucs = []
    for seed in seeds:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

        clf = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            scale_pos_weight=spw,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss",
        )

        oof_probs = cross_val_predict(
            clf, X_scaled, y, cv=cv_strat, method="predict_proba"
        )[:, 1]

        auc_val = roc_auc_score(y, oof_probs)
        aucs.append(auc_val)

        # Youden-J threshold
        fpr, tpr, thr = roc_curve(y, oof_probs)
        j = tpr - fpr
        best_idx = int(np.argmax(j))
        best_thr = float(thr[best_idx])
        y_pred = (oof_probs >= best_thr).astype(int)

        print(f"\nSeed {seed}:")
        print(f"  OOF AUC: {auc_val:.4f}")
        print(f"  Threshold: {best_thr:.4f}")
        cm = confusion_matrix(y, y_pred)
        print(f"  Confusion: {cm.tolist()}")
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        print(f"  Accuracy: {report['accuracy']:.4f}")
        print(f"  F1 (weighted): {report['weighted avg']['f1-score']:.4f}")

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  AUC across seeds: {aucs}")
    print(f"  Mean AUC: {np.mean(aucs):.4f}")
    print(f"  Std AUC:  {np.std(aucs):.4f}")
    print(f"  Min AUC:  {np.min(aucs):.4f}")
    print(f"  Max AUC:  {np.max(aucs):.4f}")


if __name__ == "__main__":
    run_validation()
