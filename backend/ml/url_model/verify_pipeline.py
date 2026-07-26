"""Reproducible audit and verification reports for the URL datasets.

This module deliberately keeps verification separate from model training.  It
can therefore inspect the source data and the serialized production bundle
without changing the holdout split used by ``train_unified.py``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional reporting dependency
    plt = None

try:
    import shap
except ImportError:  # pragma: no cover - optional reporting dependency
    shap = None

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional training dependency
    XGBClassifier = None

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml" / "datasets" / "processed"
OUT_DIR = ROOT / "ml" / "url_model" / "reports"
LOG = logging.getLogger(__name__)


def _target_column(frame: pd.DataFrame) -> str:
    for candidate in ("Result", "phishing", "status", "label", "CLASS_LABEL"):
        if candidate in frame.columns:
            return candidate
    raise ValueError("Could not identify a target column")


def _target_values(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if column == "Result":
        return (pd.to_numeric(values, errors="coerce") == -1).astype(int)
    if column == "status":
        return values.astype(str).str.strip().str.lower().eq("phishing").astype(int)
    return pd.to_numeric(values, errors="coerce").astype("Int64")


def _url_column(frame: pd.DataFrame) -> str | None:
    for column in frame.columns:
        if str(column).strip().lower() in {"url", "domain"}:
            return column
    return None


def audit_dataset(path: Path) -> dict:
    frame = pd.read_csv(path, encoding="latin-1", low_memory=False, on_bad_lines="skip")
    frame.columns = frame.columns.astype(str).str.strip()
    target = _target_column(frame)
    labels = _target_values(frame, target)
    numeric = frame.drop(columns=[target]).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    correlations = numeric.corrwith(labels.astype(float)).abs().dropna().sort_values(ascending=False)
    highly_correlated = correlations[correlations >= 0.98]
    duplicate_urls = 0
    conflicting_urls = 0
    url_column = _url_column(frame)
    if url_column:
        urls = frame[url_column].astype(str).str.strip().str.lower()
        duplicate_urls = int(urls.duplicated().sum())
        grouped = pd.DataFrame({"url": urls, "label": labels}).groupby("url")["label"].nunique()
        conflicting_urls = int((grouped > 1).sum())
    suspicious_names = [
        str(column)
        for column in frame.columns
        if re.search(r"label|target|result|class|id|index", str(column), re.I)
        and column != target
    ]
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "target": target,
        "class_balance": {str(k): int(v) for k, v in labels.value_counts(dropna=False).items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_urls": duplicate_urls,
        "conflicting_duplicate_urls": conflicting_urls,
        "missing_values": int(frame.isna().sum().sum()),
        "constant_columns": [str(c) for c in frame.columns if frame[c].nunique(dropna=False) <= 1],
        "highly_target_correlated_columns": {
            str(k): round(float(v), 6) for k, v in highly_correlated.items()
        },
        "suspicious_column_names": suspicious_names,
        "url_column": url_column,
    }


def audit_all_datasets() -> tuple[dict, dict[str, pd.DataFrame]]:
    audits: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    for path in sorted(DATA_DIR.glob("dataset*.csv")):
        key = path.stem
        audits[key] = audit_dataset(path)
        frames[key] = pd.read_csv(path, encoding="latin-1", low_memory=False, on_bad_lines="skip")
    return audits, frames


def compare_datasets(frames: dict[str, pd.DataFrame]) -> dict:
    result = {}
    url_sets = {}
    domain_sets = {}
    for name, frame in frames.items():
        column = _url_column(frame)
        if not column:
            continue
        values = frame[column].dropna().astype(str).str.strip().str.lower()
        url_sets[name] = set(values)
        domains = values.str.extract(r"^(?:[a-z][a-z0-9+.-]*://)?([^/:?#]+)", expand=False)
        domain_sets[name] = set(domains.dropna())
    names = sorted(url_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            result[f"{left}_vs_{right}"] = {
                "exact_url_overlap": len(url_sets[left] & url_sets[right]),
                "domain_overlap": len(domain_sets[left] & domain_sets[right]),
                "left_unique_urls": len(url_sets[left]),
                "right_unique_urls": len(url_sets[right]),
            }
    return result


def _dataset6() -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(DATA_DIR / "dataset6.csv")
    target = frame.pop("CLASS_LABEL").astype(int)
    frame = frame.drop(columns=["id"], errors="ignore").apply(pd.to_numeric, errors="coerce").fillna(0)
    return frame, target


def _sample(X: pd.DataFrame, y: pd.Series, limit: int, seed: int = 42):
    if len(X) <= limit:
        return X, y
    _, X_sample, _, y_sample = train_test_split(X, y, test_size=limit, stratify=y, random_state=seed)
    return X_sample, y_sample


def _best_threshold(y_true, probabilities) -> dict:
    thresholds = np.linspace(0.05, 0.95, 181)
    rows = []
    for threshold in thresholds:
        predicted = probabilities >= threshold
        rows.append({
            "threshold": float(threshold),
            "f1": f1_score(y_true, predicted, zero_division=0),
            "precision": precision_score(y_true, predicted, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
        })
    return max(rows, key=lambda row: (row["f1"], row["balanced_accuracy"]))


def run_model_verification(max_samples: int = 10000) -> dict:
    X, y = _dataset6()
    X, y = _sample(X, y, max_samples)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "logistic_regression": LogisticRegression(max_iter=500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1, class_weight="balanced"),
        "extra_trees": ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1, class_weight="balanced"),
    }
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", random_state=42,
            n_jobs=-1, tree_method="hist",
        )
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    benchmark = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=folds, scoring=scoring, n_jobs=1)
        benchmark.append({"model": name, **{metric: round(float(scores[f"test_{metric}"].mean()), 6) for metric in scoring}})
    benchmark_frame = pd.DataFrame(benchmark).sort_values(["roc_auc", "f1"], ascending=False)
    selected = benchmark_frame.iloc[0].to_dict()

    train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    selected_model = models[str(selected["model"])]
    selected_model.fit(train_X, train_y)
    probabilities = selected_model.predict_proba(test_X)[:, 1]
    threshold = _best_threshold(test_y, probabilities)
    predictions = (probabilities >= threshold["threshold"]).astype(int)
    metrics = {
        "dataset": "dataset6",
        "sample_count": int(len(X)),
        "cross_validation_folds": 5,
        "selected_model": str(selected["model"]),
        "threshold_optimization": threshold,
        "test": {
            "accuracy": accuracy_score(test_y, predictions),
            "precision": precision_score(test_y, predictions, zero_division=0),
            "recall": recall_score(test_y, predictions, zero_division=0),
            "f1": f1_score(test_y, predictions, zero_division=0),
            "roc_auc": roc_auc_score(test_y, probabilities),
            "confusion_matrix": confusion_matrix(test_y, predictions).tolist(),
        },
    }
    benchmark_frame.to_csv(OUT_DIR / "model_benchmark.csv", index=False)
    with (OUT_DIR / "cross_validation.json").open("w", encoding="utf-8") as handle:
        json.dump({"dataset": "dataset6", "sample_count": len(X), "folds": 5, "models": benchmark}, handle, indent=2)
    with (OUT_DIR / "best_parameters.json").open("w", encoding="utf-8") as handle:
        json.dump({"selected_model": selected["model"], "parameters": selected_model.get_params(), "threshold": threshold}, handle, indent=2, default=str)
    with (OUT_DIR / "final_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, default=float)
    _write_plots(test_y, probabilities, predictions, X, y, selected_model)
    _write_shap_plots(selected_model, X)
    return metrics


def _write_plots(y_true, probabilities, predictions, X, y, model) -> None:
    if plt is None:
        LOG.warning("matplotlib is unavailable; plot files were not generated")
        return
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    plt.figure(); plt.plot(fpr, tpr); plt.plot([0, 1], [0, 1], "--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.tight_layout(); plt.savefig(OUT_DIR / "roc_curve.png"); plt.close()
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    plt.figure(); plt.plot(recall, precision); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.tight_layout(); plt.savefig(OUT_DIR / "pr_curve.png"); plt.close()
    cm = confusion_matrix(y_true, predictions)
    plt.figure(); plt.imshow(cm, cmap="Blues"); plt.colorbar(); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout(); plt.savefig(OUT_DIR / "confusion_matrix.png"); plt.close()
    correlation = X.assign(target=y).corr(numeric_only=True)[["target"]].drop(index="target").sort_values("target")
    plt.figure(figsize=(5, max(5, len(correlation) / 8))); plt.imshow(correlation, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1); plt.yticks(range(len(correlation)), correlation.index, fontsize=6); plt.xticks([0], ["target"]); plt.colorbar(); plt.tight_layout(); plt.savefig(OUT_DIR / "correlation_heatmap.png", dpi=150); plt.close()
    if hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values().tail(20)
    else:
        importance = pd.Series(np.zeros(X.shape[1]), index=X.columns)
        try:
            permutation = permutation_importance(model, X.sample(min(2000, len(X)), random_state=42), y.loc[X.sample(min(2000, len(X)), random_state=42).index], n_repeats=3, random_state=42, scoring="roc_auc")
            importance = pd.Series(permutation.importances_mean, index=X.columns).sort_values().tail(20)
        except Exception as exc:
            LOG.warning("Permutation importance unavailable: %s", exc)
    plt.figure(figsize=(7, 6)); importance.plot.barh(); plt.xlabel("Importance"); plt.tight_layout(); plt.savefig(OUT_DIR / "feature_importance.png", dpi=150); plt.close()


def _write_shap_plots(model, X: pd.DataFrame) -> None:
    """Write global and local SHAP plots when the optional dependency supports the model."""
    if shap is None or plt is None:
        LOG.warning("SHAP or matplotlib is unavailable; explainability plots were not generated")
        return
    try:
        sample = X.sample(min(1000, len(X)), random_state=42)
        explainer = shap.Explainer(model, sample)
        values = explainer(sample)
        shap_values = values.values
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]
        global_importance = pd.Series(np.abs(shap_values).mean(axis=0), index=X.columns).sort_values().tail(20)
        plt.figure(figsize=(7, 6)); global_importance.plot.barh(); plt.xlabel("Mean absolute SHAP value"); plt.tight_layout(); plt.savefig(OUT_DIR / "shap_summary.png", dpi=150); plt.close()
        local_importance = pd.Series(shap_values[0], index=X.columns).sort_values()
        colors = ["#4c9be8" if value < 0 else "#e85c5c" for value in local_importance.tail(15)]
        plt.figure(figsize=(7, 5)); local_importance.tail(15).plot.barh(color=colors); plt.xlabel("SHAP value"); plt.tight_layout(); plt.savefig(OUT_DIR / "shap_local.png", dpi=150); plt.close()
    except Exception as exc:  # pragma: no cover - model/library compatibility varies
        LOG.warning("SHAP explanation failed: %s", exc)


def write_reports(audits: dict, overlaps: dict) -> None:
    lines = ["# Dataset Audit Report", "", "Generated by `verify_pipeline.py`.", "", "## Findings", ""]
    for name, audit in audits.items():
        lines.extend([f"### {name}", f"- Rows / columns: {audit['rows']} / {audit['columns']}", f"- Duplicate rows: {audit['duplicate_rows']}", f"- Duplicate URLs: {audit['duplicate_urls']} (conflicting labels: {audit['conflicting_duplicate_urls']})", f"- Missing values: {audit['missing_values']}", f"- Constant columns: {', '.join(audit['constant_columns']) or 'none'}", f"- Target-correlated columns (|r| >= 0.98): {audit['highly_target_correlated_columns'] or 'none'}", ""])
    lines.extend(["## Cross-dataset overlap", "", "```json", json.dumps(overlaps, indent=2), "```", "", "## Interpretation", "", "Dataset-specific feature schemas and constant columns require schema projection. A high target correlation or URL overlap is an audit flag, not proof of leakage; review the source column and label semantics before removing a feature."])
    (OUT_DIR / "dataset_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    model_path = ROOT / "ml" / "url_model" / "model.pkl"
    model_size = model_path.stat().st_size if model_path.exists() else 0
    (OUT_DIR / "production_report.md").write_text(
        "# Production Readiness Report\n\n"
        f"- Model artifact: `ml/url_model/model.pkl` ({model_size / 1_000_000:.2f} MB)\n"
        "- Inference schema: runtime features are projected into each model schema.\n"
        "- Stress and prediction unit tests: `backend/tests/test_url_prediction_stress.py`.\n"
        "- Run `python ml/url_model/verify_pipeline.py` to regenerate all reports.\n"
        "- Benchmark latency on the deployment host because CPU, model loading, and network checks affect API latency.\n"
        "- SHAP global/local plots are generated when the installed SHAP backend supports the selected model.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=10000)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    audits, frames = audit_all_datasets()
    write_reports(audits, compare_datasets(frames))
    run_model_verification(args.max_samples)
    LOG.info("Verification artifacts written to %s", OUT_DIR)


if __name__ == "__main__":
    main()
