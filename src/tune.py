from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC


def group_argmax(scores):
    out = []
    for i in range(0, len(scores), 4):
        out.append(int(np.argmax(scores[i:i+4])))
    return np.array(out)


def to_numpy(x):
    if hasattr(x, "get"):
        return x.get()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x)


def tune_cpu(X_train, X_val, y_train, y_val):
    grid = {
        "C": [0.5, 1.0, 2.0],
        "max_iter": [200, 400],
    }
    results = []
    for C, max_iter in product(grid["C"], grid["max_iter"]):
        clf = LogisticRegression(C=C, max_iter=max_iter, solver="liblinear", class_weight="balanced")
        clf.fit(X_train, y_train)
        pred = group_argmax(clf.decision_function(X_val))
        results.append({
            "model": "logistic_regression",
            "backend": "cpu",
            "C": C,
            "max_iter": max_iter,
            "accuracy": float(accuracy_score(y_val, pred)),
            "macro_f1": float(f1_score(y_val, pred, average="macro")),
        })
    return results


def tune_gpu_required(X_train, X_val, y_train, y_val):
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix as cupy_csr_matrix
    from cuml.linear_model import LogisticRegression as CuLogisticRegression
    from cuml.svm import LinearSVC as CuLinearSVC

    X_train_gpu = cupy_csr_matrix(X_train)
    X_val_gpu = cupy_csr_matrix(X_val)
    y_train_gpu = cp.asarray(y_train.astype(np.int32))

    results = []

    # cuML logistic regression grid
    for C, max_iter in product([0.5, 1.0, 2.0], [200, 400]):
        clf = CuLogisticRegression(C=C, max_iter=max_iter)
        clf.fit(X_train_gpu, y_train_gpu)
        pred = group_argmax(to_numpy(clf.decision_function(X_val_gpu)))
        results.append({
            "model": "logistic_regression",
            "backend": "gpu",
            "C": C,
            "max_iter": max_iter,
            "accuracy": float(accuracy_score(y_val, pred)),
            "macro_f1": float(f1_score(y_val, pred, average="macro")),
        })

    # cuML LinearSVC grid (dense workaround)
    X_train_dense = X_train_gpu.toarray()
    X_val_dense = X_val_gpu.toarray()
    for C, max_iter in product([0.5, 1.0, 2.0], [2000, 5000]):
        clf = CuLinearSVC(C=C, max_iter=max_iter)
        clf.fit(X_train_dense, y_train_gpu)
        pred = group_argmax(to_numpy(clf.decision_function(X_val_dense)))
        results.append({
            "model": "svm",
            "backend": "gpu",
            "C": C,
            "max_iter": max_iter,
            "accuracy": float(accuracy_score(y_val, pred)),
            "macro_f1": float(f1_score(y_val, pred, average="macro")),
        })

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-required", action="store_true", help="Run GPU-only tuning with cuML; fail if unavailable.")
    ap.add_argument("--use-gpu", action="store_true", help="Try GPU tuning first, then fall back to CPU if unavailable.")
    args = ap.parse_args()

    p = Path('data/processed')
    r = Path('reports')
    r.mkdir(parents=True, exist_ok=True)

    X_train = joblib.load(p / 'X_train_binary.joblib')
    X_val = joblib.load(p / 'X_val_binary.joblib')
    y_train = np.load(p / 'y_train_binary.npy')
    y_val = np.load(p / 'y_val_class.npy')

    if args.gpu_required:
        results = tune_gpu_required(X_train, X_val, y_train, y_val)
    elif args.use_gpu:
        try:
            results = tune_gpu_required(X_train, X_val, y_train, y_val)
            print("Using GPU-accelerated cuML tuning.", flush=True)
        except Exception as exc:
            print(f"GPU tuning unavailable ({exc}); falling back to CPU tuning.", flush=True)
            results = tune_cpu(X_train, X_val, y_train, y_val)
    else:
        results = tune_cpu(X_train, X_val, y_train, y_val)

    best = sorted(results, key=lambda x: (x["accuracy"], x["macro_f1"]), reverse=True)[0]
    with open(r / 'hyperparameter_tuning.json', 'w', encoding='utf-8') as f:
        json.dump({'results': results, 'best': best}, f, indent=2)


if __name__ == '__main__':
    main()
