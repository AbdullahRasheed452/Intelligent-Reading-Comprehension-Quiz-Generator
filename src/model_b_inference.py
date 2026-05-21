"""Inference helpers for Model B (distractors and hints)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import time

import joblib
import numpy as np

try:
    from src.model_b_utils import char_match_score, extract_candidates, onehot_cosine_similarity, split_sentences, word_overlap
except ModuleNotFoundError:
    from model_b_utils import char_match_score, extract_candidates, onehot_cosine_similarity, split_sentences, word_overlap

MODEL_DIR = Path("models/model_b/traditional")


@lru_cache(maxsize=1)
def load_models():
    dist_path = MODEL_DIR / "distractor_ranker.pkl"
    hint_path = MODEL_DIR / "hint_scorer.pkl"
    missing = [str(path) for path in (dist_path, hint_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Model B artifact(s): "
            + ", ".join(missing)
            + ". Run `python src/model_b_train.py` after placing data/raw/*.csv."
        )
    return joblib.load(dist_path), joblib.load(hint_path)


def _align_feature_width(model, feature_rows: list[list[float]]) -> np.ndarray:
    X = np.asarray(feature_rows, dtype=float)
    expected = getattr(model, "n_features_in_", None)
    if expected is None:
        return X
    if X.shape[1] == expected:
        return X
    if X.shape[1] > expected:
        return X[:, :expected]
    pad = np.zeros((X.shape[0], expected - X.shape[1]), dtype=float)
    return np.hstack([X, pad])


def generate_distractors(article: str, question: str, correct_answer: str, top_n: int = 3):
    dist_model, _ = load_models()
    candidates = extract_candidates(article, correct_answer, top_n=50)
    if not candidates:
        return ["Option B", "Option C", "Option D"]

    features = []
    for c in candidates:
        features.append(
            [
                word_overlap(c, correct_answer),
                word_overlap(c, question),
                onehot_cosine_similarity(c, correct_answer),
                char_match_score(c, correct_answer),
                len(c),
                article.lower().count(c),
            ]
        )

    X = _align_feature_width(dist_model, features)
    scores = dist_model.predict_proba(X)[:, 1]
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

    selected = []
    for word, _ in ranked:
        if word.lower() == correct_answer.lower():
            continue
        if any(word_overlap(word, s) > 0.5 for s in selected):
            continue
        selected.append(word)
        if len(selected) == top_n:
            break

    while len(selected) < top_n:
        selected.append(f"option_{len(selected)+1}")
    return selected


def generate_hints(article: str, question: str, correct_answer: str, n_hints: int = 3):
    _, hint_model = load_models()
    sentences = split_sentences(article)
    if not sentences:
        return [
            "Read the passage carefully.",
            "Focus on key details.",
            "The answer is in the passage.",
        ]

    features = []
    for i, sent in enumerate(sentences):
        features.append(
            [
                word_overlap(sent, question),
                word_overlap(sent, correct_answer),
                len(sent.split()),
                i / max(len(sentences), 1),
            ]
        )

    X = _align_feature_width(hint_model, features)
    scores = hint_model.predict_proba(X)[:, 1]
    ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
    hints = list(reversed([s for s, _ in ranked[:n_hints]]))
    while len(hints) < 3:
        hints.append("Re-read the passage for more clues.")
    return hints[:3]


def run_inference(article: str, question: str, correct_answer: str):
    start = time.time()
    distractors = generate_distractors(article, question, correct_answer)
    hints = generate_hints(article, question, correct_answer)
    return {
        "distractors": distractors,
        "hints": hints,
        "latency_seconds": round(time.time() - start, 3),
    }
