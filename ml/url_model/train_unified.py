"""
PhishGuard AI - Unified URL Model Training Pipeline
===================================================
Trains one XGBoost model per dataset, builds stacked meta-features from the
training partitions only, and evaluates the final ensemble on a separate,
fully held-out split from each dataset.
"""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DATA_DIR = Path("ml/datasets/processed")
OUT_DIR = Path("ml/url_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset1() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "dataset1.csv")
    df.columns = df.columns.str.strip()
    y = (df["Result"] == -1).astype(int)
    drop = ["index", "Result"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    log.info("dataset1 rows=%d phishing=%.1f%%", len(df), y.mean() * 100)
    return X, y


def load_dataset2() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "dataset2.csv")
    before = len(df)
    df = df.drop_duplicates()
    y = df["phishing"].astype(int)
    X = df.drop(columns=["phishing"])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    log.info(
        "dataset2 rows=%d removed_dupes=%d phishing=%.1f%%",
        len(df),
        before - len(df),
        y.mean() * 100,
    )
    return X, y


def load_dataset3() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "dataset3.csv")
    y = (df["status"].str.strip().str.lower() == "phishing").astype(int)
    drop = ["url", "status"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    log.info("dataset3 rows=%d phishing=%.1f%%", len(df), y.mean() * 100)
    return X, y


def load_dataset4() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "dataset4.csv")
    before = len(df)
    df = df.drop_duplicates(subset=["URL"])
    y = df["label"].astype(int)
    drop = ["FILENAME", "URL", "Domain", "TLD", "Title", "label"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    log.info(
        "dataset4 rows=%d removed_dup_urls=%d phishing=%.1f%%",
        len(df),
        before - len(df),
        y.mean() * 100,
    )
    return X, y


def load_dataset5() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(
        DATA_DIR / "dataset5.csv",
        encoding="latin-1",
        low_memory=False,
        on_bad_lines="skip",
    )
    df.columns = df.columns.str.strip()
    before = len(df)
    df = df.dropna(subset=["label"])
    df = df[np.isfinite(df["label"].astype(float))]
    df = df.drop_duplicates()
    y = df["label"].astype(float).astype(int)
    drop = ["domain", "label"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    X = X.replace([np.inf, -np.inf], 0)
    log.info(
        "dataset5 rows=%d removed_dupes=%d phishing=%.1f%%",
        len(df),
        before - len(df),
        y.mean() * 100,
    )
    return X, y


def load_dataset6() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_DIR / "dataset6.csv")
    y = df["CLASS_LABEL"].astype(int)
    drop = ["id", "CLASS_LABEL"]
    X = df.drop(columns=[c for c in drop if c in df.columns])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    log.info("dataset6 rows=%d phishing=%.1f%%", len(df), y.mean() * 100)
    return X, y


LOADERS = [
    ("ds1", load_dataset1),
    ("ds2", load_dataset2),
    ("ds3", load_dataset3),
    ("ds4", load_dataset4),
    ("ds5", load_dataset5),
    ("ds6", load_dataset6),
]

XGB_PARAMS = dict(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.75,
    colsample_bytree=0.75,
    min_child_weight=8,
    gamma=0.2,
    reg_alpha=0.5,
    reg_lambda=2.0,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split a dataset into train and holdout partitions."""
    X_arr = X.values.astype(np.float32)
    y_arr = y.values.astype(int)
    return train_test_split(
        X_arr,
        y_arr,
        test_size=test_size,
        stratify=y_arr,
        random_state=random_state,
    )


def train_base_model(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
) -> tuple[XGBClassifier, dict]:
    """Train one XGBoost model on a single dataset split."""
    log.info("Training base model: %s features=%d", name, X_train.shape[1])

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    params = {**XGB_PARAMS, "scale_pos_weight": pos_weight}
    model = XGBClassifier(**params)

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_holdout, y_holdout)],
        verbose=False,
    )

    y_prob = model.predict_proba(X_holdout)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_holdout, y_pred)
    f1 = f1_score(y_holdout, y_pred, zero_division=0)

    unique_classes = np.unique(y_holdout)
    if len(unique_classes) < 2:
        auc = float("nan")
        log.warning("%s - only one class in holdout set, AUC undefined", name)
    else:
        auc = roc_auc_score(y_holdout, y_prob)

    log.info(
        "%s -> AUC=%s ACC=%.4f F1=%.4f (holdout n=%d)",
        name,
        f"{auc:.4f}" if not np.isnan(auc) else "N/A",
        acc,
        f1,
        len(y_holdout),
    )

    label_names = ["Legit", "Phishing"][: len(unique_classes)]
    log.info(
        "\n%s",
        classification_report(
            y_holdout,
            y_pred,
            labels=sorted(unique_classes.tolist()),
            target_names=label_names,
            zero_division=0,
        ),
    )

    metrics = {
        "auc": round(float(auc), 4) if not np.isnan(auc) else None,
        "accuracy": round(float(acc), 4),
        "f1": round(float(f1), 4),
        "n_holdout": int(len(y_holdout)),
    }
    return model, metrics


def build_stacked_features(
    train_sets: list[tuple[str, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """Build stacked meta-features from training partitions only."""
    log.info("Building stacked meta-features via 5-fold OOF...")
    all_meta: list[np.ndarray] = []
    all_y: list[np.ndarray] = []

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, X_arr, y_arr in train_sets:
        oof_probs = np.zeros(len(y_arr), dtype=np.float32)
        pos_weight = (y_arr == 0).sum() / max((y_arr == 1).sum(), 1)
        params = {**XGB_PARAMS, "scale_pos_weight": pos_weight, "n_estimators": 120}

        for tr_idx, val_idx in cv.split(X_arr, y_arr):
            model = XGBClassifier(**params)
            model.fit(
                X_arr[tr_idx],
                y_arr[tr_idx],
                eval_set=[(X_arr[val_idx], y_arr[val_idx])],
                verbose=False,
            )
            oof_probs[val_idx] = model.predict_proba(X_arr[val_idx])[:, 1]

        all_meta.append(oof_probs)
        all_y.append(y_arr)
        log.info("OOF AUC %s: %.4f", name, roc_auc_score(y_arr, oof_probs))

    meta_X_parts: list[np.ndarray] = []
    meta_y_parts: list[np.ndarray] = []
    for dataset_index, (probs, y_arr) in enumerate(zip(all_meta, all_y)):
        ds_indicator = np.full(len(probs), dataset_index, dtype=np.float32)
        meta_X_parts.append(np.column_stack([probs, ds_indicator]))
        meta_y_parts.append(y_arr)

    return np.vstack(meta_X_parts), np.concatenate(meta_y_parts)


def train_meta_learner(meta_X: np.ndarray, meta_y: np.ndarray) -> tuple[XGBClassifier, dict]:
    """Train the final meta-learner on stacked OOF probabilities."""
    log.info("Training meta-learner on stacked features shape=%s", meta_X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        meta_X, meta_y, test_size=0.20, stratify=meta_y, random_state=42
    )

    meta_model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_weight=5,
        gamma=0.2,
        reg_alpha=0.3,
        reg_lambda=1.5,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    meta_model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_prob = meta_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    auc = roc_auc_score(y_test, y_prob)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    log.info("Meta-learner -> AUC=%.4f ACC=%.4f F1=%.4f", auc, acc, f1)
    log.info(
        "\n%s",
        classification_report(y_test, y_pred, target_names=["Legit", "Phishing"]),
    )

    metrics = {
        "auc": round(float(auc), 4),
        "accuracy": round(float(acc), 4),
        "f1": round(float(f1), 4),
        "n_samples": int(len(y_test)),
    }
    return meta_model, metrics


def evaluate_holdout_ensemble(
    base_models: list[tuple[str, XGBClassifier, pd.DataFrame, pd.Series]],
    holdout_sets: list[tuple[str, np.ndarray, np.ndarray]],
    meta_model: XGBClassifier,
) -> dict:
    """Evaluate the stacked ensemble on fully unseen holdout data."""
    model_by_name = {name: model for name, model, _, _ in base_models}
    meta_rows: list[np.ndarray] = []
    meta_labels: list[np.ndarray] = []

    for dataset_index, (name, X_holdout, y_holdout) in enumerate(holdout_sets):
        model = model_by_name[name]
        y_prob = model.predict_proba(X_holdout)[:, 1]
        ds_indicator = np.full(len(y_holdout), float(dataset_index), dtype=np.float32)
        meta_rows.append(np.column_stack([y_prob.astype(np.float32), ds_indicator]))
        meta_labels.append(y_holdout.astype(int))

    meta_X = np.vstack(meta_rows)
    meta_y = np.concatenate(meta_labels)
    y_prob_final = meta_model.predict_proba(meta_X)[:, 1]
    y_pred_final = (y_prob_final >= 0.5).astype(int)

    final_auc = roc_auc_score(meta_y, y_prob_final)
    final_f1 = f1_score(meta_y, y_pred_final)
    final_acc = accuracy_score(meta_y, y_pred_final)
    cm = confusion_matrix(meta_y, y_pred_final).tolist()

    log.info("=" * 60)
    log.info("EXTERNAL HOLDOUT RESULTS")
    log.info("  AUC      : %.4f", final_auc)
    log.info("  Accuracy : %.4f", final_acc)
    log.info("  F1       : %.4f", final_f1)
    log.info("  Confusion Matrix: %s", cm)
    log.info("=" * 60)

    return {
        "auc": round(float(final_auc), 4),
        "accuracy": round(float(final_acc), 4),
        "f1": round(float(final_f1), 4),
        "confusion_matrix": cm,
        "n_samples": int(len(meta_y)),
    }


def save_artifacts(
    base_models: list[tuple[str, XGBClassifier, pd.DataFrame, pd.Series]],
    meta_model: XGBClassifier,
    metrics: dict,
) -> None:
    """Save all models and metadata to ml/url_model/."""
    bundle = {
        "base_models": {name: model for name, model, _, _ in base_models},
        "meta_model": meta_model,
        "feature_names": {name: list(X.columns) for name, _, X, _ in base_models},
        "runtime_feature_names": None,
        "metrics": metrics,
    }
    out_path = OUT_DIR / "model.pkl"
    joblib.dump(bundle, out_path, compress=3)
    log.info("Saved model bundle -> %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)

    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info("Saved metrics -> %s", OUT_DIR / "metrics.json")


def main() -> None:
    log.info("=" * 60)
    log.info("PhishGuard AI - Unified URL Model Training")
    log.info("=" * 60)

    datasets: list[tuple[str, pd.DataFrame, pd.Series]] = []
    for name, loader in LOADERS:
        try:
            X, y = loader()
            datasets.append((name, X, y))
        except Exception as exc:
            log.error("Failed to load %s: %s", name, exc)

    log.info("Loaded %d datasets", len(datasets))

    base_models: list[tuple[str, XGBClassifier, pd.DataFrame, pd.Series]] = []
    train_sets: list[tuple[str, np.ndarray, np.ndarray]] = []
    holdout_sets: list[tuple[str, np.ndarray, np.ndarray]] = []
    per_ds_metrics: dict[str, dict] = {}

    for name, X, y in datasets:
        X_train, X_holdout, y_train, y_holdout = split_dataset(X, y)
        model, holdout_metrics = train_base_model(name, X_train, y_train, X_holdout, y_holdout)

        base_models.append((name, model, X, y))
        train_sets.append((name, X_train, y_train))
        holdout_sets.append((name, X_holdout, y_holdout))
        per_ds_metrics[name] = {
            "holdout": holdout_metrics,
            "n_samples": int(len(y)),
            "train_samples": int(len(y_train)),
            "holdout_samples": int(len(y_holdout)),
            "n_features": int(X.shape[1]),
            "phishing_pct": round(float(y.mean() * 100), 2),
        }

    meta_X, meta_y = build_stacked_features(train_sets)
    meta_model, internal_metrics = train_meta_learner(meta_X, meta_y)
    holdout_metrics = evaluate_holdout_ensemble(base_models, holdout_sets, meta_model)
    total_samples = int(sum(len(y) for _, _, y in datasets))
    total_train_samples = int(sum(len(y_train) for _, _, y_train in train_sets))
    total_holdout_samples = int(sum(len(y_holdout) for _, _, y_holdout in holdout_sets))

    metrics = {
        "ensemble": holdout_metrics,
        "internal_validation": internal_metrics,
        "per_dataset": per_ds_metrics,
        "total_samples": total_samples,
        "total_train_samples": total_train_samples,
        "total_holdout_samples": total_holdout_samples,
    }

    save_artifacts(base_models, meta_model, metrics)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
