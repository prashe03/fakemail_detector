from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix, hstack

from src.features import extract_structural_matrix
from src.load_emails import read_csv_rows
from src.models import (
    BalancedLogisticRegression,
    CalibratedLinearSVM,
    EmailDetectorModel,
    MultinomialNaiveBayes,
)
from src.vectorize import EmailFeaturePipeline, FeatureScaler, build_feature_pipeline

CLEANED_CSV = PROJECT_DIR / "dataset" / "cleaned_emails.csv"
MODELS_DIR = PROJECT_DIR / "models"


def stratified_split_indices(
    y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for cls in (0, 1):
        cls_indices = [i for i, val in enumerate(y) if int(val) == cls]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_ratio)))
        test_idx.extend(cls_indices[:n_test])
        train_idx.extend(cls_indices[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]

    for cls in (0, 1):
        cls_indices = [i for i, val in enumerate(y) if int(val) == cls]
        rng.shuffle(cls_indices)
        for pos, idx in enumerate(cls_indices):
            folds[pos % n_splits].append(idx)

    splits: list[tuple[list[int], list[int]]] = []
    for val_fold in range(n_splits):
        val_idx = list(folds[val_fold])
        tr_idx = [idx for f_i, f_list in enumerate(folds) if f_i != val_fold for idx in f_list]
        splits.append((tr_idx, val_idx))
    return splits


def _roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = max(float(np.sum(y_true == 1)), 1.0)
    n_neg = max(float(np.sum(y_true == 0)), 1.0)

    tp = np.cumsum(y_sorted == 1) / n_pos
    fp = np.cumsum(y_sorted == 0) / n_neg
    tpr = np.concatenate([[0.0], tp, [1.0]])
    fpr = np.concatenate([[0.0], fp, [1.0]])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def _pr_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = max(float(np.sum(y_true == 1)), 1.0)

    tp_cum = np.cumsum(y_sorted == 1).astype(np.float64)
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    precision = tp_cum / ranks
    recall = tp_cum / n_pos

    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = float(np.sum((recall - recall_prev) * precision))

    rec_plot = np.concatenate([[0.0], recall])
    prec_plot = np.concatenate([[1.0], precision])
    return rec_plot, prec_plot, ap


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    _, _, roc_auc = _roc_curve_points(y_true, y_prob)
    _, _, pr_auc = _pr_curve_points(y_true, y_prob)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _save_evaluation_plots(
    y_test: np.ndarray,
    best_probs: np.ndarray,
    best_name: str,
    cm: list[list[int]],
    output_dir: Path,
) -> None:
    cm_arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    classes = ["Ham (0)", "Fake/Spam (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=f"Confusion Matrix — {best_name}",
    )
    thresh = cm_arr.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm_arr[i, j]),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=13,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fpr, tpr, roc_auc = _roc_curve_points(y_test, best_probs)
    rec, prec, pr_auc = _pr_curve_points(y_test, best_probs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color="#2b7bba", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title(f"ROC Curve — {best_name}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower right")

    axes[1].plot(rec, prec, color="#d94e4e", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title(f"Precision-Recall Curve — {best_name}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(output_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)


def _fit_shared_fold_features(
    tr_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> tuple[EmailFeaturePipeline, csr_matrix, csr_matrix, csr_matrix, csr_matrix]:
    """Fit word+char TF-IDF once per fold and produce both standard- and minmax-scaled matrices."""
    pipe = build_feature_pipeline(scale_mode="standard")
    tr_texts = [str(r.get("clean_text") or "") for r in tr_rows]
    val_texts = [str(r.get("clean_text") or "") for r in val_rows]

    x_tr_word = pipe.word_vec.fit_transform(tr_texts)
    x_tr_char = pipe.char_vec.fit_transform(tr_texts)
    x_tr_tfidf = hstack([x_tr_word, x_tr_char], format="csr")

    x_val_word = pipe.word_vec.transform(val_texts)
    x_val_char = pipe.char_vec.transform(val_texts)
    x_val_tfidf = hstack([x_val_word, x_val_char], format="csr")

    tr_struct_raw = extract_structural_matrix(tr_rows)
    val_struct_raw = extract_structural_matrix(val_rows)

    pipe.scaler.fit(tr_struct_raw)
    x_tr_std = hstack([x_tr_tfidf, csr_matrix(pipe.scaler.transform(tr_struct_raw))], format="csr")
    x_val_std = hstack([x_val_tfidf, csr_matrix(pipe.scaler.transform(val_struct_raw))], format="csr")

    minmax_scaler = FeatureScaler(mode="minmax")
    x_tr_mm = hstack([x_tr_tfidf, csr_matrix(minmax_scaler.fit_transform(tr_struct_raw))], format="csr")
    x_val_mm = hstack([x_val_tfidf, csr_matrix(minmax_scaler.transform(val_struct_raw))], format="csr")

    return pipe, x_tr_std, x_val_std, x_tr_mm, x_val_mm


def train_and_evaluate(
    cleaned_csv: Path = CLEANED_CSV,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train candidate models with stratified CV + held-out test set and save the best pipeline."""
    if not cleaned_csv.exists():
        raise FileNotFoundError(f"Missing {cleaned_csv}. Run src/preprocess.py first.")

    raw_rows = read_csv_rows(cleaned_csv)
    non_empty = [r for r in raw_rows if (r.get("clean_text") or "").strip()]
    before_dedup = len(non_empty)

    seen_keys: set[tuple[str, str]] = set()
    dedup_rows: list[dict[str, Any]] = []
    for row in non_empty:
        key = (row.get("clean_text", ""), row.get("label", ""))
        if key not in seen_keys:
            seen_keys.add(key)
            dedup_rows.append(row)
    after_dedup = len(dedup_rows)

    y_all = np.asarray([1 if (r.get("label", "").lower() == "spam") else 0 for r in dedup_rows], dtype=int)
    train_idx, test_idx = stratified_split_indices(y_all, test_ratio=0.20, seed=42)

    train_rows = [dedup_rows[i] for i in train_idx]
    test_rows = [dedup_rows[i] for i in test_idx]
    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    cv_splits = stratified_kfold_indices(y_train, n_splits=5, seed=42)
    candidate_names = ["LogisticRegression", "CalibratedLinearSVM", "MultinomialNB"]
    cv_acc: dict[str, dict[str, list[float]]] = {
        name: {"f1": [], "roc": [], "pr": []} for name in candidate_names
    }

    print("Running 5-fold Stratified Cross-Validation...")
    for fold_idx, (tr_i, val_i) in enumerate(cv_splits, start=1):
        _, x_tr_std, x_val_std, x_tr_mm, x_val_mm = _fit_shared_fold_features(
            [train_rows[k] for k in tr_i],
            [train_rows[k] for k in val_i],
        )
        y_tr_f, y_val_f = y_train[tr_i], y_train[val_i]

        fold_specs = {
            "LogisticRegression": (BalancedLogisticRegression(C=2.0), x_tr_std, x_val_std),
            "CalibratedLinearSVM": (CalibratedLinearSVM(C=1.0), x_tr_std, x_val_std),
            "MultinomialNB": (MultinomialNaiveBayes(alpha=0.2), x_tr_mm, x_val_mm),
        }
        for name, (clf, x_tr_m, x_val_m) in fold_specs.items():
            clf.fit(x_tr_m, y_tr_f)
            val_probs = clf.predict_proba(x_val_m)[:, 1]
            metrics = evaluate_predictions(y_val_f, val_probs)
            cv_acc[name]["f1"].append(metrics["f1"])
            cv_acc[name]["roc"].append(metrics["roc_auc"])
            cv_acc[name]["pr"].append(metrics["pr_auc"])
        print(f"  Fold {fold_idx}/5 done", flush=True)

    # Fit on full training split & evaluate on held-out test split
    std_pipe, x_train_std, x_test_std, x_train_mm, x_test_mm = _fit_shared_fold_features(
        train_rows,
        test_rows,
    )
    mm_pipe = build_feature_pipeline(scale_mode="minmax")
    mm_pipe.word_vec = std_pipe.word_vec
    mm_pipe.char_vec = std_pipe.char_vec
    mm_pipe.scaler.fit(extract_structural_matrix(train_rows))

    full_specs = {
        "LogisticRegression": (BalancedLogisticRegression(C=2.0), std_pipe, x_train_std, x_test_std),
        "CalibratedLinearSVM": (CalibratedLinearSVM(C=1.0), std_pipe, x_train_std, x_test_std),
        "MultinomialNB": (MultinomialNaiveBayes(alpha=0.2), mm_pipe, x_train_mm, x_test_mm),
    }

    benchmarks: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, EmailDetectorModel] = {}
    test_probs_map: dict[str, np.ndarray] = {}

    for name, (clf, feat_pipe, x_tr_m, x_te_m) in full_specs.items():
        clf.fit(x_tr_m, y_train)
        test_probs = clf.predict_proba(x_te_m)[:, 1]
        test_metrics = evaluate_predictions(y_test, test_probs)

        benchmarks[name] = {
            "cv_f1_mean": round(float(np.mean(cv_acc[name]["f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_acc[name]["roc"])), 4),
            "cv_pr_auc_mean": round(float(np.mean(cv_acc[name]["pr"])), 4),
            "test": test_metrics,
        }
        fitted_models[name] = EmailDetectorModel(features=feat_pipe, classifier=clf)
        test_probs_map[name] = test_probs

    best_name = max(
        benchmarks,
        key=lambda n: (
            benchmarks[n]["test"]["f1"],
            benchmarks[n]["test"]["pr_auc"],
            benchmarks[n]["cv_f1_mean"],
        ),
    )
    best_model = fitted_models[best_name]
    best_probs = test_probs_map[best_name]
    best_test = benchmarks[best_name]["test"]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, models_dir / "fake_email_detector.joblib")
    _save_evaluation_plots(
        y_test=y_test,
        best_probs=best_probs,
        best_name=best_name,
        cm=best_test["confusion_matrix"],
        output_dir=models_dir,
    )

    metrics_payload = {
        "best_model": best_name,
        "dataset": {
            "rows_before_dedup": before_dedup,
            "rows_after_dedup": after_dedup,
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "train_spam_count": int(np.sum(y_train)),
            "test_spam_count": int(np.sum(y_test)),
        },
        "benchmarks": benchmarks,
    }
    (models_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nTraining completed! Best model:", best_name)
    print(json.dumps(benchmarks[best_name], indent=2))
    print("Saved model to:", models_dir / "fake_email_detector.joblib")
    print("Saved metrics to:", models_dir / "metrics.json")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
