"""
PhishGuard AI - Runtime-native URL model training (v2)
========================================================
Trains ONE XGBoost model directly on the exact features the backend
extracts at inference time (app.ml.feature_extractor, 81 features),
using the raw URLs from datasets 3, 4 and 5.

Why: the previous bundle (train_unified.py) trained 6 models on 6
different precomputed feature schemas and projected runtime features
into them fuzzily, zero-filling anything unmatched. It also treated
dataset4's label as 1=phishing, but in that dataset 1=legitimate and
0=phishing, so that base model was inverted at runtime.

This script:
  * loads raw URLs + labels from ds3/ds4/ds5 (ds4 label flipped),
  * deduplicates URLs and drops label conflicts,
  * extracts runtime features in parallel,
  * stratified train/val/test split (70/10/20, seed 42),
  * trains XGBoost (400 trees max, depth 6, early stopping on val),
  * evaluates the OLD bundle through the real runtime predictor on a
    stratified sample of the same test set for an honest comparison,
  * saves a bundle in the same format url_predictor.py already loads:
    {"base_models": {"runtime": model},
     "feature_names": {"runtime": [...81 names...]}, "metrics": {...}}

Run from backend/:  python -m ml.url_model.train_runtime
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
DATA_DIR = BACKEND / "ml" / "datasets" / "processed"
OUT_DIR = BACKEND / "ml" / "url_model"

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.06,
    subsample=0.85,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.5,
    eval_metric="logloss",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1,
    tree_method="hist",
)


def load_raw_urls() -> pd.DataFrame:
    frames = []
    df3 = pd.read_csv(DATA_DIR / "dataset3.csv", usecols=["url", "status"])
    frames.append(pd.DataFrame({
        "url": df3["url"].astype(str),
        "y": (df3["status"].str.strip().str.lower() == "phishing").astype(int),
        "source": "ds3",
    }))
    df4 = pd.read_csv(DATA_DIR / "dataset4.csv", usecols=["URL", "label"])
    frames.append(pd.DataFrame({
        "url": df4["URL"].astype(str),
        # dataset4 (PhiUSIIL): label 1 = legitimate, 0 = phishing
        "y": (1 - df4["label"].astype(int)),
        "source": "ds4",
    }))
    df5 = pd.read_csv(DATA_DIR / "dataset5.csv", usecols=["domain", "label"],
                      encoding="latin-1", low_memory=False, on_bad_lines="skip")
    df5 = df5.dropna(subset=["label"])
    frames.append(pd.DataFrame({
        "url": df5["domain"].astype(str),
        "y": df5["label"].astype(float).astype(int),  # 1 = phishing
        "source": "ds5",
    }))
    df = pd.concat(frames, ignore_index=True)
    df["url"] = df["url"].str.strip()
    df = df[df["url"].str.len() > 3]
    before = len(df)
    # Drop URLs that appear with conflicting labels, then dedupe.
    conflicts = df.groupby("url")["y"].nunique()
    bad = conflicts[conflicts > 1].index
    df = df[~df["url"].isin(bad)].drop_duplicates(subset=["url"])
    log.info("raw rows=%d deduped=%d conflict_urls_dropped=%d phishing=%.1f%%",
             before, len(df), len(bad), df["y"].mean() * 100)
    log.info("by source:\n%s", df.groupby("source")["y"].agg(["count", "mean"]))
    return df.reset_index(drop=True)


def _extract(url: str) -> list[float]:
    from app.ml.feature_extractor import extract_url_features
    return extract_url_features(url).to_list()


def metrics(y_true, y_prob) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_samples": int(len(y_true)),
    }


def evaluate_old_bundle(test_df: pd.DataFrame, sample_n: int = 30000) -> dict | None:
    """Score the previous bundle through the real runtime predictor."""
    old_path = OUT_DIR / "model.pkl"
    if not old_path.exists():
        return None
    try:
        old_bundle = joblib.load(old_path)
        if set(old_bundle.get("base_models", {})) == {"runtime"}:
            log.info("existing bundle is already runtime model; skipping old eval")
            return None
        from app.ml import url_predictor
        url_predictor._bundle = old_bundle
        url_predictor._model_weights = url_predictor._compute_model_weights(old_bundle)
        sample = test_df.groupby("y", group_keys=False).apply(
            lambda g: g.sample(min(len(g), sample_n // 2), random_state=42)
        )
        probs = np.array([url_predictor.predict_url(u)["probability"]
                          for u in sample["url"]])
        result = metrics(sample["y"].values, probs)
        result["note"] = "old 6-model ensemble via runtime projection, same test sample"
        log.info("OLD bundle on test sample: %s", result)
        return result
    except Exception as exc:  # comparison is best-effort, never block training
        log.warning("old bundle evaluation failed: %s", exc)
        return None


def main() -> None:
    from app.ml.feature_extractor import URLFeatures
    feature_names = URLFeatures.feature_names()
    log.info("runtime features: %d", len(feature_names))

    df = load_raw_urls()
    with Pool() as pool:
        X = np.array(pool.map(_extract, df["url"].tolist(), chunksize=2000),
                     dtype=np.float32)
    y = df["y"].values.astype(int)
    log.info("feature matrix %s", X.shape)

    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx, test_size=0.20, stratify=y, random_state=42)
    idx_train, idx_val = train_test_split(
        idx_train, test_size=0.125, stratify=y[idx_train], random_state=42)
    log.info("train=%d val=%d test=%d", len(idx_train), len(idx_val), len(idx_test))

    old_metrics = evaluate_old_bundle(df.iloc[idx_test].reset_index(drop=True))

    pos_weight = (y[idx_train] == 0).sum() / max((y[idx_train] == 1).sum(), 1)
    model = XGBClassifier(**{**XGB_PARAMS, "scale_pos_weight": pos_weight})
    model.fit(X[idx_train], y[idx_train],
              eval_set=[(X[idx_val], y[idx_val])], verbose=False)
    log.info("best_iteration=%s", getattr(model, "best_iteration", None))

    test_prob = model.predict_proba(X[idx_test])[:, 1]
    new_metrics = metrics(y[idx_test], test_prob)
    log.info("NEW model test: %s", new_metrics)

    importances = sorted(zip(feature_names, model.feature_importances_.tolist()),
                         key=lambda t: -t[1])[:15]

    bundle_metrics = {
        "ensemble": {**new_metrics, "auc": new_metrics["roc_auc"]},
        "per_dataset": {"runtime": {"holdout": {
            "auc": new_metrics["roc_auc"],
            "accuracy": new_metrics["accuracy"],
            "f1": new_metrics["f1"],
            "n_holdout": new_metrics["n_samples"],
        }}},
        "model": "xgboost_runtime_v2",
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "top_features": [{"name": n, "importance": round(float(v), 4)}
                         for n, v in importances],
        "training": {
            "sources": "dataset3+dataset4(label flipped: 1=legitimate)+dataset5 raw URLs",
            "total_samples": int(len(df)),
            "train_samples": int(len(idx_train)),
            "val_samples": int(len(idx_val)),
            "test_samples": int(len(idx_test)),
            "phishing_pct": round(float(y.mean() * 100), 2),
            "params": {k: v for k, v in XGB_PARAMS.items()},
            "best_iteration": int(getattr(model, "best_iteration", -1) or -1),
        },
        "old_bundle_on_test_sample": old_metrics,
    }
    bundle = {
        "base_models": {"runtime": model},
        "meta_model": None,
        "feature_names": {"runtime": feature_names},
        "runtime_feature_names": feature_names,
        "metrics": bundle_metrics,
    }
    out = OUT_DIR / "model.pkl"
    joblib.dump(bundle, out, compress=3)
    log.info("saved %s (%.1f MB)", out, out.stat().st_size / 1e6)
    # Committed artifact: XGBoost native JSON (text). url_predictor
    # prefers model.json + metrics.json over the local pkl cache.
    json_out = OUT_DIR / "model.json"
    model.save_model(str(json_out))
    log.info("saved %s (%.1f MB)", json_out, json_out.stat().st_size / 1e6)
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(bundle_metrics, f, indent=2)
    reports = OUT_DIR / "reports"
    reports.mkdir(exist_ok=True)
    with open(reports / "runtime_v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(bundle_metrics, f, indent=2)
    log.info("done")


if __name__ == "__main__":
    main()
