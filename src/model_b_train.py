"""Train Model B components (distractor ranker + hint scorer)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

try:
    from src.model_b_utils import (
        char_match_score,
        clean_text,
        extract_candidates,
        get_options,
        load_data,
        onehot_cosine_similarity,
        split_sentences,
        word_overlap,
    )
except ModuleNotFoundError:
    from model_b_utils import (
        char_match_score,
        clean_text,
        extract_candidates,
        get_options,
        load_data,
        onehot_cosine_similarity,
        split_sentences,
        word_overlap,
    )


def build_distractor_training_data(df, max_rows: int = 5000):
    X, y = [], []
    for _, row in df.head(max_rows).iterrows():
        correct, distractors = get_options(row)
        candidates = extract_candidates(row["article"], correct, top_n=30)

        distractor_words = set()
        for d in distractors:
            distractor_words.update(clean_text(d).split())

        for candidate in candidates:
            features = [
                word_overlap(candidate, correct),
                word_overlap(candidate, row["question"]),
                onehot_cosine_similarity(candidate, correct),
                char_match_score(candidate, correct),
                len(candidate),
                row["article"].lower().count(candidate),
            ]
            label = 1 if candidate in distractor_words else 0
            X.append(features)
            y.append(label)
    return np.array(X), np.array(y)


def build_hint_training_data(df, max_rows: int = 3000):
    X, y = [], []
    for _, row in df.head(max_rows).iterrows():
        correct, _ = get_options(row)
        sentences = split_sentences(row["article"])

        for i, sent in enumerate(sentences):
            overlap_q = word_overlap(sent, row["question"])
            overlap_a = word_overlap(sent, correct)
            sent_len = len(sent.split())
            position = i / max(len(sentences), 1)
            X.append([overlap_q, overlap_a, sent_len, position])
            y.append(1 if (overlap_q > 0.1 or overlap_a > 0.1) else 0)
    return np.array(X), np.array(y)


def main() -> None:
    train_df, _, _ = load_data()
    report_dir = Path("reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    X_dist, y_dist = build_distractor_training_data(train_df, max_rows=5000)
    X_tr, X_val, y_tr, y_val = train_test_split(X_dist, y_dist, test_size=0.2, random_state=42, stratify=y_dist)
    dist_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    dist_model.fit(X_tr, y_tr)
    y_pred = dist_model.predict(X_val)
    dist_metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_val, y_pred, labels=[0, 1]).tolist(),
    }
    print(
        f"distractor ranker -> precision: {dist_metrics['precision']:.3f}, "
        f"recall: {dist_metrics['recall']:.3f}, f1: {dist_metrics['f1']:.3f}"
    )

    X_hint, y_hint = build_hint_training_data(train_df, max_rows=3000)
    X_tr2, X_val2, y_tr2, y_val2 = train_test_split(X_hint, y_hint, test_size=0.2, random_state=42, stratify=y_hint)
    hint_model = LogisticRegression(max_iter=1000, class_weight="balanced")
    hint_model.fit(X_tr2, y_tr2)
    y_pred2 = hint_model.predict(X_val2)
    hint_metrics = {
        "accuracy": float(accuracy_score(y_val2, y_pred2)),
        "precision": float(precision_score(y_val2, y_pred2, zero_division=0)),
        "recall": float(recall_score(y_val2, y_pred2, zero_division=0)),
        "f1": float(f1_score(y_val2, y_pred2, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_val2, y_pred2, labels=[0, 1]).tolist(),
    }
    print(
        f"hint scorer -> precision: {hint_metrics['precision']:.3f}, "
        f"recall: {hint_metrics['recall']:.3f}, f1: {hint_metrics['f1']:.3f}"
    )

    out_dir = Path("models/model_b/traditional")
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(dist_model, out_dir / "distractor_ranker.pkl")
    joblib.dump(hint_model, out_dir / "hint_scorer.pkl")
    (report_dir / "model_b_training_metrics.json").write_text(
        json.dumps({"distractor_ranker": dist_metrics, "hint_scorer": hint_metrics}, indent=2),
        encoding="utf-8",
    )
    print(f"Model B artifacts saved in {out_dir}/")


if __name__ == "__main__":
    main()
