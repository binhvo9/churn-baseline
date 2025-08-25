#!/usr/bin/env python3
# src/train_model.py

import os, json, argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
import joblib


def build_pipeline(numeric_cols, categorical_cols):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=2000))
        ]
    )
    return pipe


def main(args):
    # --- paths
    data_path = args.data
    target_col = args.target
    model_path = args.out
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # --- load data
    df = pd.read_csv(data_path)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {list(df.columns)}")

    # Coerce common numeric-like strings if any (safe no-op otherwise)
    for col in df.select_dtypes(include="object").columns:
        # try casting if looks numeric-ish; ignore if not
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except Exception:
            pass

    # --- X / y
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Ensure binary labels 0/1 where possible
    if y.dtype == "O":
        y = y.astype(str).str.strip().str.lower().map({"no": 0, "0": 0, "false": 0, "yes": 1, "1": 1, "true": 1}).fillna(y)
    if y.dtype == "O":
        # if still object, try factorize to 0/1
        codes, uniques = pd.factorize(y)
        if len(uniques) != 2:
            raise ValueError(f"Target must be binary; got classes: {list(uniques)}")
        y = pd.Series(codes, index=y.index)

    # --- split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- columns by type
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    # --- pipeline
    pipe = build_pipeline(numeric_cols, categorical_cols)

    # --- fit
    pipe.fit(X_train, y_train)

    # --- eval
    y_pred = pipe.predict(X_test)
    # predict_proba exists for LogisticRegression
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }

    # thresholds sweep (giống bạn đang dùng)
    thresholds = np.arange(0.1, 0.91, 0.05)
    rows = []
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        prec = precision_score(y_test, y_pred_t, zero_division=0)
        rec = recall_score(y_test, y_pred_t, zero_division=0)
        f1 = f1_score(y_test, y_pred_t, zero_division=0)
        rows.append((round(t, 2), round(prec, 4), round(rec, 4), round(f1, 4)))
    thr_df = pd.DataFrame(rows, columns=["threshold", "precision", "recall", "f1"])
    thr_df.to_csv("reports/thresholds.csv", index=False)

    # confusion matrix @ best F1
    best_row = max(rows, key=lambda x: x[3])
    best_t = best_row[0]
    y_pred_best = (y_proba >= best_t).astype(int)
    cm = confusion_matrix(y_test, y_pred_best)
    metrics["best_threshold_by_f1"] = {
        "threshold": best_t,
        "precision": best_row[1],
        "recall": best_row[2],
        "f1": best_row[3],
        "confusion_matrix": cm.tolist(),
    }

    # --- save model
    joblib.dump(pipe, model_path)

    # --- save metrics
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("✅ Model saved:", model_path)
    print("✅ Metrics saved: reports/metrics.json")
    print("✅ Threshold table: reports/thresholds.csv")
    print(f"🎯 Best threshold by F1 = {best_t}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Logistic Regression churn model")
    parser.add_argument("--data", type=str, default="data/churn.csv", help="Path to CSV data")
    parser.add_argument("--target", type=str, default="Churn", help="Target column name")
    parser.add_argument("--out", type=str, default="models/logreg_churn.pkl", help="Where to save the model")
    args = parser.parse_args()
    main(args)
