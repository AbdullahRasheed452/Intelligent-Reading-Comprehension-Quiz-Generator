"""Evaluation for Model A answer verification models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import pandas as pd

try:
    from src.model_a import build_question_level_tabular_from_long, build_question_level_rich_from_long
except ModuleNotFoundError:
    from model_a import build_question_level_tabular_from_long, build_question_level_rich_from_long


def _to_numpy(x):
    if hasattr(x, "get"):
        return x.get()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x)


def decision_scores(model, X):
    return _to_numpy(model.decision_function(X))


def probability_scores(model, X):
    return _to_numpy(model.predict_proba(X)[:, 1])


def score_model(model, X):
    if hasattr(model, "predict_proba"):
        return probability_scores(model, X)
    return decision_scores(model, X)


def group_softmax(scores: np.ndarray, group_size: int = 4) -> np.ndarray:
    arr = _to_numpy(scores).astype(float)
    out = np.zeros_like(arr, dtype=float)
    for i in range(0, len(arr), group_size):
        chunk = arr[i : i + group_size]
        chunk = chunk - np.max(chunk)
        exp = np.exp(chunk)
        denom = float(np.sum(exp))
        out[i : i + group_size] = exp / denom if denom > 0 else np.full(len(chunk), 1.0 / max(len(chunk), 1))
    return out


def blend_scores(score_map: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    total = np.zeros_like(next(iter(score_map.values())), dtype=float)
    for name, weight in weights.items():
        if name in score_map and weight > 0:
            total += float(weight) * group_softmax(score_map[name])
    return total


def question_level_meta_features(score_map: dict[str, np.ndarray], model_order: list[str], group_size: int = 4) -> np.ndarray:
    if not model_order:
        return np.zeros((0, 0), dtype=float)
    n_items = len(score_map[model_order[0]])
    n_q = n_items // group_size
    X_meta = np.zeros((n_q, group_size * len(model_order)), dtype=float)
    for j, name in enumerate(model_order):
        probs = group_softmax(score_map[name], group_size=group_size)
        for i in range(n_q):
            X_meta[i, j * group_size : (j + 1) * group_size] = probs[i * group_size : (i + 1) * group_size]
    return X_meta


def group_argmax(scores: np.ndarray, group_size: int = 4) -> np.ndarray:
    scores = _to_numpy(scores)
    return np.asarray([int(np.argmax(scores[i : i + group_size])) for i in range(0, len(scores), group_size)], dtype=int)


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "exact_match": float((y_true == y_pred).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def question_level_concat(X, group_size: int = 4):
    n_rows = X.shape[0] - (X.shape[0] % group_size)
    rows = []
    for i in range(0, n_rows, group_size):
        rows.append(hstack([X[i + j] for j in range(group_size)], format="csr"))
    return vstack(rows, format="csr") if rows else None


def evaluate_model_a(processed_dir: Path, model_dir: Path) -> dict[str, Any]:
    X_test = joblib.load(processed_dir / "X_test_binary.joblib")
    y_test = np.load(processed_dir / "y_test_class.npy")

    rows: dict[str, Any] = {}
    raw_scores: dict[str, np.ndarray] = {}
    model_specs = {
        "logistic_regression": model_dir / "logistic_regression.joblib",
        "svm": model_dir / "svm.joblib",
        "naive_bayes": model_dir / "naive_bayes.joblib",
        "soft_voting_ensemble": model_dir / "soft_voting_ensemble.joblib",
    }
    for name, path in model_specs.items():
        if not path.exists():
            continue
        model = joblib.load(path)
        scores = score_model(model, X_test)
        raw_scores[name] = scores
        rows[name] = metric_row(y_test, group_argmax(scores))

    blend_path = model_dir / "blend_weights.json"
    if blend_path.exists() and raw_scores:
        weights = json.loads(blend_path.read_text(encoding="utf-8"))
        blend = blend_scores(raw_scores, weights)
        rows["weighted_blend"] = metric_row(y_test, group_argmax(blend))

    meta_path = model_dir / "question_meta_chooser.joblib"
    if meta_path.exists() and raw_scores:
        bundle = joblib.load(meta_path)
        meta_model = bundle["model"]
        order = bundle.get("order", [])
        order = [name for name in order if name in raw_scores]
        if order:
            X_meta = question_level_meta_features(raw_scores, order)
            y_pred = _to_numpy(meta_model.predict(X_meta))
            rows["question_meta_chooser"] = metric_row(y_test, y_pred)

    qmc_path = model_dir / "question_level_multiclass_lr.joblib"
    if qmc_path.exists():
        qmc = joblib.load(qmc_path)
        Xq = question_level_concat(X_test, group_size=4)
        if Xq is not None and Xq.shape[0] > 0:
            n = min(Xq.shape[0], len(y_test))
            y_pred = _to_numpy(qmc.predict(Xq[:n]))
            rows["question_level_multiclass_lr"] = metric_row(y_test[:n], y_pred)

    qmc_tab_path = model_dir / "question_level_multiclass_tabular.joblib"
    test_long_path = processed_dir / "test_long.csv"
    if qmc_tab_path.exists() and test_long_path.exists():
        qmc_tab = joblib.load(qmc_tab_path)
        test_long = pd.read_csv(test_long_path)
        X_tab, y_tab = build_question_level_tabular_from_long(test_long, group_size=4)
        if len(X_tab) and len(y_tab):
            y_pred = _to_numpy(qmc_tab.predict(X_tab))
            rows["question_level_multiclass_tabular"] = metric_row(y_tab, y_pred)

    qmc_rich_path = model_dir / "question_level_multiclass_rich_rf.joblib"
    if qmc_rich_path.exists() and test_long_path.exists():
        qmc_rich = joblib.load(qmc_rich_path)
        test_long = pd.read_csv(test_long_path)
        X_rich, y_rich = build_question_level_rich_from_long(test_long, group_size=4)
        if len(X_rich) and len(y_rich):
            y_pred = _to_numpy(qmc_rich.predict(X_rich))
            rows["question_level_multiclass_rich_rf"] = metric_row(y_rich, y_pred)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Model A on the processed test split.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/model_a/traditional"))
    parser.add_argument("--output", type=Path, default=Path("reports/test_metrics.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = evaluate_model_a(args.processed_dir, args.model_dir)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
