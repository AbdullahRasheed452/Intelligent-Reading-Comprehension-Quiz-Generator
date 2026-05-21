"""Dataset loading, cleaning, and feature engineering for the RACE project."""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LABEL_MAP = {"A": 0, "B": 1, "C": 2, "D": 3}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
OPTION_LABELS = ["A", "B", "C", "D"]


def clean_text(text: str) -> str:
    """Lowercase text, normalize whitespace, and remove punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.translate(str.maketrans("", "", string.punctuation))


def tokenize(text: str) -> list[str]:
    return [token for token in clean_text(text).split() if token]


def lexical_overlap(a: str, b: str) -> float:
    a_tokens = set(tokenize(a))
    b_tokens = set(tokenize(b))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def word_overlap(text1: str, text2: str) -> float:
    return lexical_overlap(text1, text2)


def split_sentences(article: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", str(article))
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 10]


def extract_candidates(article: str, correct_answer: str, top_n: int = 30) -> list[str]:
    """Frequency-based distractor candidates from content-like passage words."""
    words = tokenize(article)
    answer_words = set(tokenize(correct_answer))
    freq: dict[str, int] = {}
    for word in words:
        if len(word) > 3 and word not in answer_words:
            freq[word] = freq.get(word, 0) + 1
    ranked = sorted(freq.items(), key=lambda item: (-item[1], item[0]))
    return [word for word, _ in ranked[:top_n]]


def get_options(row: pd.Series) -> tuple[str, list[str]]:
    correct_label = str(row["answer"])
    correct_text = str(row[correct_label])
    distractors = [str(row[label]) for label in OPTION_LABELS if label != correct_label]
    return correct_text, distractors


def load_data(raw_dir: Path = Path("data/raw")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        "train": raw_dir / "train.csv",
        "test": raw_dir / "test.csv",
        "val": raw_dir / "val.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing dataset file(s): "
            + ", ".join(missing)
            + ". Expected train.csv, val.csv, and test.csv in data/raw/."
        )
    train = pd.read_csv(paths["train"]).dropna(subset=OPTION_LABELS).reset_index(drop=True)
    test = pd.read_csv(paths["test"]).dropna(subset=OPTION_LABELS).reset_index(drop=True)
    val = pd.read_csv(paths["val"]).dropna(subset=OPTION_LABELS).reset_index(drop=True)
    return train, test, val


def build_long_format(
    df: pd.DataFrame,
    negatives_per_question: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    rng = np.random.RandomState(seed)
    for _, row in df.iterrows():
        answer = str(row.get("answer", ""))
        options = OPTION_LABELS.copy()
        if negatives_per_question is not None:
            wrong = [option for option in options if option != answer]
            keep_wrong = set(rng.choice(wrong, size=min(negatives_per_question, len(wrong)), replace=False))
            options = [answer] + sorted(keep_wrong)
        for option in options:
            records.append(
                {
                    "id": row.get("id", ""),
                    "article": row.get("article", ""),
                    "question": row.get("question", ""),
                    "option_label": option,
                    "option_text": row.get(option, ""),
                    "is_correct": int(option == answer),
                    "target_class": LABEL_MAP.get(answer, -1),
                }
            )
    return pd.DataFrame.from_records(records)


def build_feature_text(df_long: pd.DataFrame) -> list[str]:
    return [
        " ".join([clean_text(article), clean_text(question), clean_text(option)])
        for article, question, option in zip(
            df_long["article"],
            df_long["question"],
            df_long["option_text"],
        )
    ]


def handcrafted_features(df_long: pd.DataFrame) -> np.ndarray:
    rows: list[list[float]] = []
    for _, row in df_long.iterrows():
        article = str(row["article"])
        question = str(row["question"])
        option = str(row["option_text"])

        q_tokens = tokenize(question)
        o_tokens = tokenize(option)
        a_tokens = tokenize(article)
        article_token_set = set(a_tokens)

        contains_ratio = (
            sum(1 for token in o_tokens if token in article_token_set) / len(o_tokens)
            if o_tokens and article_token_set
            else 0.0
        )
        rows.append(
            [
                len(q_tokens),
                len(o_tokens),
                len(a_tokens),
                lexical_overlap(question, option),
                lexical_overlap(article, option),
                lexical_overlap(article, question),
                contains_ratio,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def cosine_feature_from_sparse(X_text: csr_matrix, group_size: int = 4) -> np.ndarray:
    values = np.zeros((X_text.shape[0], 1), dtype=np.float32)
    for start in range(0, X_text.shape[0], group_size):
        group = X_text[start : start + group_size]
        sim = cosine_similarity(group)
        for i in range(group.shape[0]):
            values[start + i, 0] = 0.0 if group.shape[0] == 1 else float((sim[i].sum() - 1.0) / (group.shape[0] - 1))
    return values


def fit_vectorizer(
    texts: Iterable[str],
    max_features: int = 12000,
    min_df: int = 5,
    representation: str = "onehot",
):
    if representation == "tfidf":
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=0.95,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
    else:
        vectorizer = CountVectorizer(
            binary=True,
            ngram_range=(1, 2),
            min_df=min_df,
            max_df=0.95,
            max_features=max_features,
            dtype=np.float32,
        )
    vectorizer.fit(texts)
    return vectorizer


def transform_with_features(df_long: pd.DataFrame, vectorizer) -> tuple[csr_matrix, np.ndarray]:
    X_text = vectorizer.transform(build_feature_text(df_long))
    X_lex = handcrafted_features(df_long)
    X_cos = cosine_feature_from_sparse(X_text)
    X = hstack([X_text, csr_matrix(np.hstack([X_lex, X_cos]))], format="csr")
    y = df_long["is_correct"].astype(int).to_numpy()
    return X, y


def question_level_labels(df: pd.DataFrame) -> np.ndarray:
    return df["answer"].map(LABEL_MAP).fillna(-1).astype(int).to_numpy()


def maybe_sample(df: pd.DataFrame, max_rows: Optional[int], seed: int) -> pd.DataFrame:
    if max_rows is None or max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.sample(n=max_rows, random_state=seed).reset_index(drop=True)


def _split_signature(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    def row_key_set(df: pd.DataFrame) -> set[str]:
        cols = [c for c in ["article", "question", "A", "B", "C", "D", "answer"] if c in df.columns]
        if not cols:
            return set()
        keyed = df[cols].fillna("").astype(str).agg("\u241f".join, axis=1)
        return set(keyed.tolist())

    train_keys = row_key_set(train_df)
    val_keys = row_key_set(val_df)
    test_keys = row_key_set(test_df)

    overlap_train_val = len(train_keys & val_keys)
    overlap_train_test = len(train_keys & test_keys)
    overlap_val_test = len(val_keys & test_keys)

    return {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_val_overlap_ids": int(len(set(train_df.get("id", [])) & set(val_df.get("id", [])))),
        "train_test_overlap_ids": int(len(set(train_df.get("id", [])) & set(test_df.get("id", [])))),
        "val_test_overlap_ids": int(len(set(val_df.get("id", [])) & set(test_df.get("id", [])))),
        "train_val_overlap_content_keys": int(overlap_train_val),
        "train_test_overlap_content_keys": int(overlap_train_test),
        "val_test_overlap_content_keys": int(overlap_val_test),
        "split_leakage_flag": bool(overlap_train_val > 0 or overlap_train_test > 0 or overlap_val_test > 0),
        "split_leakage_note": (
            "ID overlap can be benign if IDs are only split-local; content-key overlap indicates potential leakage."
        ),
    }


def run_preprocessing(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    out_dir: Path,
    max_train_rows: Optional[int] = None,
    max_val_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
    seed: int = 42,
    train_negatives_per_question: Optional[int] = None,
    vectorizer_max_features: int = 12000,
    vectorizer_min_df: int = 5,
    fit_text_sample_size: int = 300000,
    representation: str = "onehot",
    use_gpu: bool = False,
    gpu_required: bool = False,
) -> dict[str, object]:
    if use_gpu and gpu_required:
        raise RuntimeError("GPU preprocessing was requested, but this project uses the required sklearn one-hot pipeline.")
    if use_gpu:
        print("GPU preprocessing not used: running required sklearn one-hot/bag-of-words pipeline.", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_df = maybe_sample(pd.read_csv(train_path), max_train_rows, seed)
    val_df = maybe_sample(pd.read_csv(val_path), max_val_rows, seed)
    test_df = maybe_sample(pd.read_csv(test_path), max_test_rows, seed)

    train_long = build_long_format(train_df, train_negatives_per_question, seed)
    val_long = build_long_format(val_df, None, seed)
    test_long = build_long_format(test_df, None, seed)

    train_text = build_feature_text(train_long)
    if fit_text_sample_size > 0 and len(train_text) > fit_text_sample_size:
        sample_idx = np.random.RandomState(seed).choice(len(train_text), size=fit_text_sample_size, replace=False)
        fit_text = [train_text[i] for i in sample_idx]
    else:
        fit_text = train_text

    vectorizer = fit_vectorizer(
        fit_text,
        max_features=vectorizer_max_features,
        min_df=vectorizer_min_df,
        representation=representation,
    )

    X_train, y_train_binary = transform_with_features(train_long, vectorizer)
    X_val, y_val_binary = transform_with_features(val_long, vectorizer)
    X_test, y_test_binary = transform_with_features(test_long, vectorizer)

    y_train_class = question_level_labels(train_df)
    y_val_class = question_level_labels(val_df)
    y_test_class = question_level_labels(test_df)

    joblib.dump(X_train, out_dir / "X_train_binary.joblib")
    joblib.dump(X_val, out_dir / "X_val_binary.joblib")
    joblib.dump(X_test, out_dir / "X_test_binary.joblib")
    np.save(out_dir / "y_train_binary.npy", y_train_binary)
    np.save(out_dir / "y_val_binary.npy", y_val_binary)
    np.save(out_dir / "y_test_binary.npy", y_test_binary)
    np.save(out_dir / "y_train_class.npy", y_train_class)
    np.save(out_dir / "y_val_class.npy", y_val_class)
    np.save(out_dir / "y_test_class.npy", y_test_class)

    train_long.to_csv(out_dir / "train_long.csv", index=False)
    val_long.to_csv(out_dir / "val_long.csv", index=False)
    test_long.to_csv(out_dir / "test_long.csv", index=False)

    metadata = {
        **_split_signature(train_df, val_df, test_df),
        "train_long_rows": int(len(train_long)),
        "val_long_rows": int(len(val_long)),
        "test_long_rows": int(len(test_long)),
        "feature_representation": "binary_one_hot_bag_of_words" if representation == "onehot" else "tfidf",
        "vectorizer_vocab_size": int(len(vectorizer.vocabulary_)),
        "vectorizer_max_features": vectorizer_max_features,
        "vectorizer_min_df": vectorizer_min_df,
        "train_negatives_per_question": train_negatives_per_question,
        "fit_text_sample_size": fit_text_sample_size,
        "X_train_shape": list(X_train.shape),
        "X_val_shape": list(X_val.shape),
        "X_test_shape": list(X_test.shape),
        "handcrafted_features": [
            "question_length",
            "option_length",
            "article_length",
            "question_option_overlap",
            "article_option_overlap",
            "article_question_overlap",
            "option_tokens_in_article_ratio",
            "mean_option_cosine_similarity",
        ],
    }
    (out_dir / "preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    joblib.dump({"vectorizer": vectorizer, "metadata": metadata}, out_dir / "feature_artifacts.joblib")
    print(json.dumps(metadata, indent=2))
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RACE preprocessing and feature engineering.")
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/raw/val.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-train-rows", type=int, default=20000)
    parser.add_argument("--max-val-rows", type=int, default=5000)
    parser.add_argument("--max-test-rows", type=int, default=5000)
    parser.add_argument(
        "--train-negatives-per-question",
        type=int,
        default=-1,
        help="How many wrong options to keep per train question. Use -1 for all negatives.",
    )
    parser.add_argument("--vectorizer-max-features", type=int, default=12000)
    parser.add_argument("--vectorizer-min-df", type=int, default=5)
    parser.add_argument("--fit-text-sample-size", type=int, default=300000)
    parser.add_argument("--representation", choices=["onehot", "tfidf"], default="onehot")
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--gpu-required", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_preprocessing(
        train_path=args.train,
        val_path=args.val,
        test_path=args.test,
        out_dir=args.out,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        max_test_rows=args.max_test_rows,
        seed=args.seed,
        train_negatives_per_question=(None if args.train_negatives_per_question is not None and args.train_negatives_per_question < 0 else args.train_negatives_per_question),
        vectorizer_max_features=args.vectorizer_max_features,
        vectorizer_min_df=args.vectorizer_min_df,
        fit_text_sample_size=args.fit_text_sample_size,
        representation=args.representation,
        use_gpu=args.use_gpu or args.gpu_required,
        gpu_required=args.gpu_required,
    )
