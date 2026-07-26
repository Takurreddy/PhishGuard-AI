"""
Dataset preprocessing for PhishGuard AI URL training.

Reads raw datasets from ml/datasets/ and writes cleaned versions to
ml/datasets/processed/ so training always starts from the same normalized
inputs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

RAW_DIR = Path("ml/datasets")
PROCESSED_DIR = RAW_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DATASET4_URL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
]


def _save_dataset(df: pd.DataFrame, name: str, metadata: dict) -> None:
    out_path = PROCESSED_DIR / name
    df.to_csv(out_path, index=False)
    metadata["output_rows"] = int(len(df))
    metadata["output_columns"] = int(len(df.columns))
    log.info("saved %s rows=%d cols=%d", name, len(df), len(df.columns))


def _clean_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for column in frame.columns:
        if frame[column].dtype.kind in "biufc":
            frame[column] = frame[column].fillna(0)
    return frame.fillna(0)


def preprocess_dataset1() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW_DIR / "dataset1.csv")
    original_rows = len(df)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()
    df["Result"] = pd.to_numeric(df["Result"], errors="coerce")
    df = df.dropna(subset=["Result"])
    df["Result"] = df["Result"].astype(int)
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset1.csv",
        "original_rows": original_rows,
        "removed_duplicates": int(original_rows - len(df)),
        "label_column": "Result",
    }


def preprocess_dataset2() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW_DIR / "dataset2.csv")
    original_rows = len(df)
    df = df.drop_duplicates()
    df["phishing"] = pd.to_numeric(df["phishing"], errors="coerce")
    df = df.dropna(subset=["phishing"])
    df["phishing"] = df["phishing"].astype(int)
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset2.csv",
        "original_rows": original_rows,
        "removed_duplicates": int(original_rows - len(df)),
        "label_column": "phishing",
    }


def preprocess_dataset3() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW_DIR / "dataset3.csv")
    original_rows = len(df)
    df.columns = df.columns.str.strip()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df = df[df["status"].isin({"legitimate", "phishing"})]
    df = df.drop_duplicates()
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset3.csv",
        "original_rows": original_rows,
        "removed_duplicates": int(original_rows - len(df)),
        "label_column": "status",
    }


def preprocess_dataset4() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW_DIR / "dataset4.csv")
    original_rows = len(df)
    df = df.drop_duplicates(subset=["URL"])
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    keep_columns = [c for c in DATASET4_URL_FEATURES if c in df.columns]
    drop_columns = [
        c
        for c in df.columns
        if c not in keep_columns and c not in {"FILENAME", "URL", "Domain", "TLD", "Title", "label"}
    ]
    df = df.drop(columns=drop_columns, errors="ignore")
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset4.csv",
        "original_rows": original_rows,
        "removed_duplicate_urls": int(original_rows - len(df)),
        "removed_non_url_features": drop_columns,
        "label_column": "label",
    }


def preprocess_dataset5() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(
        RAW_DIR / "dataset5.csv",
        encoding="latin-1",
        low_memory=False,
        on_bad_lines="skip",
    )
    original_rows = len(df)
    df.columns = df.columns.str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[np.isfinite(df["label"])]
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates()
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset5.csv",
        "original_rows": original_rows,
        "removed_duplicates": int(original_rows - len(df)),
        "label_column": "label",
    }


def preprocess_dataset6() -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(RAW_DIR / "dataset6.csv")
    original_rows = len(df)
    df["CLASS_LABEL"] = pd.to_numeric(df["CLASS_LABEL"], errors="coerce")
    df = df.dropna(subset=["CLASS_LABEL"])
    df["CLASS_LABEL"] = df["CLASS_LABEL"].astype(int)
    df = df.drop_duplicates()
    df = _clean_numeric_frame(df)
    return df, {
        "source": "dataset6.csv",
        "original_rows": original_rows,
        "removed_duplicates": int(original_rows - len(df)),
        "label_column": "CLASS_LABEL",
    }


def main() -> None:
    tasks = [
        ("dataset1.csv", preprocess_dataset1),
        ("dataset2.csv", preprocess_dataset2),
        ("dataset3.csv", preprocess_dataset3),
        ("dataset4.csv", preprocess_dataset4),
        ("dataset5.csv", preprocess_dataset5),
        ("dataset6.csv", preprocess_dataset6),
    ]

    metadata: dict[str, dict] = {}
    for file_name, processor in tasks:
        df, info = processor()
        _save_dataset(df, file_name, info)
        metadata[file_name] = info

    metadata_path = PROCESSED_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    log.info("saved metadata %s", metadata_path)


if __name__ == "__main__":
    main()
