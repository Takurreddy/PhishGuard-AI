"""
Train XGBoost URL phishing classifier.

Usage:
    python train.py --data datasets/urls.csv --output model.pkl

Dataset CSV format:
    url,label
    https://example.com,0
    https://paypal-login.xyz,1
"""
import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

# Add backend to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "backend"))
from app.ml.feature_extractor import URLFeatures, extract_url_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_dataset(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load CSV and extract features for all URLs."""
    df = pd.read_csv(csv_path)
    assert "url" in df.columns and "label" in df.columns, "CSV must have 'url' and 'label' columns"

    logger.info("Extracting features for %d URLs...", len(df))
    features = []
    labels = []
    skipped = 0

    for _, row in df.iterrows():
        try:
            f = extract_url_features(str(row["url"]))
            features.append(f.to_list())
            labels.append(int(row["label"]))
        except Exception as e:
            logger.debug("Skipping URL %s: %s", row["url"], e)
            skipped += 1

    if skipped:
        logger.warning("Skipped %d URLs due to extraction errors", skipped)

    return np.array(features), np.array(labels)


def train(data_path: str, output_path: str) -> None:
    X, y = load_dataset(data_path)
    logger.info("Dataset: %d samples, %d features, %.1f%% phishing",
                len(X), X.shape[1], y.mean() * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y == 0).sum() / (y == 1).sum(),  # handle class imbalance
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    logger.info("CV ROC-AUC: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    # Final training
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)

    logger.info("Test ROC-AUC: %.4f", auc)
    logger.info("\n%s", classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    # Feature importance
    feature_names = URLFeatures.feature_names()
    importances = model.feature_importances_
    top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
    logger.info("Top 10 features:")
    for name, imp in top_features:
        logger.info("  %-35s %.4f", name, imp)

    # Save
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    logger.info("Model saved to %s", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost URL phishing classifier")
    parser.add_argument("--data", default="datasets/urls.csv", help="Path to training CSV")
    parser.add_argument("--output", default="model.pkl", help="Output model path")
    args = parser.parse_args()
    train(args.data, args.output)
