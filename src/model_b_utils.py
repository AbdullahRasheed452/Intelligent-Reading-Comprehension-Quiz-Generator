"""Utilities for Model B (distractor and hint pipeline)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train/test/val CSVs used by this project."""
    paths = {
        "train": Path("data/raw/train.csv"),
        "test": Path("data/raw/test.csv"),
        "val": Path("data/raw/val.csv"),
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing dataset file(s): "
            + ", ".join(missing)
            + ". Place the RACE CSVs under data/raw/ before training or evaluation."
        )

    train_df = pd.read_csv(paths["train"])
    test_df = pd.read_csv(paths["test"])
    val_df = pd.read_csv(paths["val"])

    subset = ["A", "B", "C", "D"]
    train_df = train_df.dropna(subset=subset).reset_index(drop=True)
    test_df = test_df.dropna(subset=subset).reset_index(drop=True)
    val_df = val_df.dropna(subset=subset).reset_index(drop=True)
    return train_df, test_df, val_df


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_options(row: pd.Series) -> Tuple[str, List[str]]:
    correct_label = row["answer"]
    correct_text = row[correct_label]
    distractors = [row[opt] for opt in ["A", "B", "C", "D"] if opt != correct_label]
    return correct_text, distractors


def split_sentences(article: str) -> List[str]:
    sentences = re.split(r"(?<=[.!?])\s+", str(article))
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def extract_candidates(article: str, correct_answer: str, top_n: int = 20) -> List[str]:
    words = clean_text(article).split()
    correct_words = set(clean_text(correct_answer).split())

    freq: dict[str, int] = {}
    for word in words:
        if len(word) > 3:
            freq[word] = freq.get(word, 0) + 1

    candidates = [(word, count) for word, count in freq.items() if word not in correct_words]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [word for word, _ in candidates[:top_n]]


def word_overlap(text1: str, text2: str) -> float:
    set1 = set(clean_text(text1).split())
    set2 = set(clean_text(text2).split())
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def char_match_score(text1: str, text2: str) -> float:
    """Character-level overlap ratio used by distractor ranking."""
    c1 = set(clean_text(text1))
    c2 = set(clean_text(text2))
    if not c1 or not c2:
        return 0.0
    return len(c1 & c2) / len(c1 | c2)


def onehot_cosine_similarity(text1: str, text2: str) -> float:
    """Cosine similarity over binary one-hot bag-of-words vectors for two strings."""
    t1 = clean_text(text1)
    t2 = clean_text(text2)
    if not t1 or not t2:
        return 0.0
    vec = CountVectorizer(binary=True)
    X = vec.fit_transform([t1, t2])
    return float(cosine_similarity(X[0], X[1])[0, 0])
