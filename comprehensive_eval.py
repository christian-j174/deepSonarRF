"""
comprehensive_eval.py — Full local evaluation of the SpectrumX pipeline.

Three analyses:
  1. Simulate competition eval — call evaluate(filename) on each sample
  2. Error analysis — find consistently misclassified samples across seeds
  3. Hold-out test — retrain on 80%, test on unseen 20%

Run from project root:  python comprehensive_eval.py
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, confusion_matrix,
    classification_report, roc_curve, f1_score,
)
from xgboost import XGBClassifier

# -- Setup --
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

DATASET_ROOT = os.path.join(BASE_DIR, "competition_dataset", "kdoke@hamilton.edu")
CSV_PATH = os.path.join(DATASET_ROOT, "VLA_brutal", "groundtruth.csv")
DATA_DIR = os.path.join(DATASET_ROOT, "trainingData")
FEATURES_CSV = os.path.join(BASE_DIR, "features.csv")


def separator(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


# ======================================================================
#  PART 1: SIMULATE COMPETITION EVAL
# ======================================================================
def simulate_competition_eval():
    separator("PART 1: SIMULATE COMPETITION EVAL (main.py evaluate)")

    from main import evaluate

    df = pd.read_csv(CSV_PATH)
    file_map = {}
    for f in os.listdir(DATA_DIR):
        if f.endswith(".npy"):
            file_map[f] = os.path.join(DATA_DIR, f)

    y_true, y_pred = [], []
    errors = []
    filenames = []
    times = []

    for i, row in df.iterrows():
        fname = row["filename"]
        label = int(row["label"])
        if fname not in file_map:
            continue

        fpath = file_map[fname]
        t0 = time.time()
        try:
            pred = evaluate(fpath)
            elapsed = time.time() - t0
            y_true.append(label)
            y_pred.append(pred)
            filenames.append(fname)
            times.append(elapsed)
        except Exception as e:
            errors.append((fname, str(e)))

        if (i + 1) % 40 == 0:
            print(f"  Evaluated {i+1}/{len(df)} samples...")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)

    print(f"Samples evaluated: {len(y_true)}")
    print(f"Errors: {len(errors)}")
    print(f"Avg time per sample: {np.mean(times):.2f}s")
    print(f"\nAccuracy: {acc:.4f}")
    print(f"F1 (weighted): {f1:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"                Predicted 0  Predicted 1")
    print(f"  Actual 0 (noise):   {cm[0,0]:>5d}      {cm[0,1]:>5d}")
    print(f"  Actual 1 (signal):  {cm[1,0]:>5d}      {cm[1,1]:>5d}")
    print(f"\n{classification_report(y_true, y_pred, target_names=['noise', 'signal'], zero_division=0)}")

    # Identify misclassified samples
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) > 0:
        print(f"\n--- Misclassified samples ({len(wrong_idx)}) ---")
        for idx in wrong_idx:
            truth = "signal" if y_true[idx] == 1 else "noise"
            pred_str = "signal" if y_pred[idx] == 1 else "noise"
            print(f"  {filenames[idx]:>30s}  true={truth:<6s}  pred={pred_str:<6s}")
    else:
        print("\nNo misclassifications!")

    return filenames, y_true, y_pred


# ======================================================================
#  PART 2: ERROR ANALYSIS (multi-seed consistency)
# ======================================================================
def error_analysis(seeds=[42, 123, 777, 2024, 999]):
    separator("PART 2: ERROR ANALYSIS (multi-seed consistency)")

    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in ["label", "filename"]]
    X = df[feature_cols].values
    y = df["label"].values
    fnames = df["filename"].values

    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    spw = n_neg / n_pos if n_pos > 0 else 1.0

    print(f"Features: {len(feature_cols)}, Samples: {len(y)}")
    print(f"Class balance: {n_neg} neg / {n_pos} pos")

    # Track per-sample errors across seeds
    n_samples = len(y)
    error_count = np.zeros(n_samples, dtype=int)
    all_probs = np.zeros((len(seeds), n_samples))

    for si, seed in enumerate(seeds):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        clf = XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            scale_pos_weight=spw, reg_alpha=0.1, reg_lambda=1.0,
            random_state=seed, n_jobs=-1, eval_metric="logloss",
        )

        oof_probs = cross_val_predict(clf, X_scaled, y, cv=cv, method="predict_proba")[:, 1]
        all_probs[si] = oof_probs

        # Get per-seed threshold
        fpr, tpr, thr = roc_curve(y, oof_probs)
        best_thr = float(thr[int(np.argmax(tpr - fpr))])
        y_pred = (oof_probs >= best_thr).astype(int)
        wrong = (y_pred != y)
        error_count += wrong.astype(int)

        auc_val = roc_auc_score(y, oof_probs)
        n_wrong = int(wrong.sum())
        print(f"  Seed {seed:>5d}: AUC={auc_val:.4f}, errors={n_wrong}, threshold={best_thr:.4f}")

    # Find consistently misclassified samples
    print(f"\n--- Error Frequency ({len(seeds)} seeds) ---")
    for threshold_errors in range(len(seeds), 0, -1):
        count = int((error_count >= threshold_errors).sum())
        if count > 0:
            print(f"  Wrong in {threshold_errors}/{len(seeds)} seeds: {count} samples")

    # Show the worst offenders
    hard_idx = np.where(error_count >= 3)[0]
    if len(hard_idx) > 0:
        print(f"\n--- Hard samples (wrong in 3+ seeds) ---")
        print(f"  {'Filename':>35s}  {'Label':>6s}  {'Errors':>6s}  {'Avg Prob':>9s}  {'Verdict':>10s}")
        for idx in hard_idx:
            label_str = "signal" if y[idx] == 1 else "noise"
            avg_p = float(np.mean(all_probs[:, idx]))
            verdict = "FP" if y[idx] == 0 else "FN"
            print(f"  {fnames[idx]:>35s}  {label_str:>6s}  {error_count[idx]:>3d}/{len(seeds)}   {avg_p:>8.4f}   {verdict:>10s}")

        # Analyze error patterns
        n_fn = int(sum(1 for i in hard_idx if y[i] == 1))
        n_fp = int(sum(1 for i in hard_idx if y[i] == 0))
        print(f"\n  Pattern: {n_fn} false negatives (missed signals), {n_fp} false positives (false alarms)")
    else:
        print("\n  No samples consistently misclassified across 3+ seeds!")

    # Confidence calibration
    print(f"\n--- Confidence Distribution ---")
    avg_probs = np.mean(all_probs, axis=0)
    for bucket_low, bucket_high in [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0)]:
        mask = (avg_probs >= bucket_low) & (avg_probs < bucket_high)
        n_in = int(mask.sum())
        if n_in > 0:
            actual_pos_rate = float(y[mask].mean())
            print(f"  P({bucket_low:.1f}-{bucket_high:.1f}): {n_in:>4d} samples, actual positive rate: {actual_pos_rate:.3f}")

    return fnames, error_count, all_probs, y


# ======================================================================
#  PART 3: HOLD-OUT TEST (retrain on 80%, test on unseen 20%)
# ======================================================================
def holdout_test(n_splits=5, test_size=0.20):
    separator(f"PART 3: HOLD-OUT TEST ({n_splits} random {int(test_size*100)}% splits)")

    df = pd.read_csv(FEATURES_CSV)
    feature_cols = [c for c in df.columns if c not in ["label", "filename"]]
    X = df[feature_cols].values
    y = df["label"].values

    aucs, accs, f1s = [], [], []
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=42)

    for split_idx, (train_idx, test_idx) in enumerate(splitter.split(X, y)):
        print(f"\n--- Split {split_idx+1}/{n_splits} (train={len(train_idx)}, test={len(test_idx)}) ---")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        spw = n_neg / n_pos if n_pos > 0 else 1.0

        clf = XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            scale_pos_weight=spw, reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, eval_metric="logloss",
        )
        clf.fit(X_train_s, y_train)

        # Get threshold from training CV
        train_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        train_oof = cross_val_predict(clf, X_train_s, y_train, cv=train_cv, method="predict_proba")[:, 1]
        fpr, tpr, thr = roc_curve(y_train, train_oof)
        best_thr = float(thr[int(np.argmax(tpr - fpr))]) - 0.15

        # Predict on held-out test
        test_probs = clf.predict_proba(X_test_s)[:, 1]
        test_auc = roc_auc_score(y_test, test_probs)
        test_pred = (test_probs >= best_thr).astype(int)
        test_acc = accuracy_score(y_test, test_pred)
        test_f1 = f1_score(y_test, test_pred, average="weighted")

        print(f"  AUC: {test_auc:.4f}  Acc: {test_acc:.4f}  F1: {test_f1:.4f}  Thr: {best_thr:.4f}")
        cm = confusion_matrix(y_test, test_pred)
        print(f"  Confusion: TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")

        aucs.append(test_auc)
        accs.append(test_acc)
        f1s.append(test_f1)

    separator("HOLD-OUT TEST SUMMARY")
    print(f"  AUC:  {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}  (min={np.min(aucs):.4f}, max={np.max(aucs):.4f})")
    print(f"  Acc:  {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print(f"  F1:   {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
    print(f"\n  NOTE: These scores are on truly unseen data (not used in training).")

    return aucs, accs, f1s


# ======================================================================
#  MAIN
# ======================================================================
if __name__ == "__main__":
    separator("COMPREHENSIVE EVALUATION -- SpectrumX UPRM Pipeline (DSP-only)")

    print("This script runs 3 analyses:\n")
    print("  Part 1: Simulate competition -- test evaluate() on all files")
    print("  Part 2: Error analysis -- find hard samples across 5 seeds")
    print("  Part 3: Hold-out test -- retrain on 80%, test on 20%\n")

    # -- Part 1: Competition simulation --
    fnames_sim, y_true_sim, y_pred_sim = simulate_competition_eval()

    # -- Part 2: Error analysis --
    fnames_err, err_counts, all_probs, y_err = error_analysis()

    # -- Part 3: Hold-out test --
    aucs, accs, f1s = holdout_test(n_splits=5, test_size=0.20)

    # -- Final Summary --
    separator("FINAL SUMMARY")

    sim_acc = accuracy_score(y_true_sim, y_pred_sim)
    n_hard = int((err_counts >= 3).sum())

    print(f"  Competition sim accuracy:  {sim_acc:.4f}")
    print(f"  Consistently hard samples: {n_hard}")
    print(f"  Hold-out AUC (mean):       {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    print(f"  Hold-out Acc (mean):       {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print()

    if np.mean(aucs) >= 0.95:
        print("  VERDICT: Model generalizes well. Ready for competition.")
    elif np.mean(aucs) >= 0.90:
        print("  VERDICT: Good but room for improvement.")
    else:
        print("  VERDICT: Significant overfitting detected.")
