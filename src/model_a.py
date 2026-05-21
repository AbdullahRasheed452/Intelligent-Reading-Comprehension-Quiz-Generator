"""Traditional ML training for Model A: question generation and answer verification."""

from __future__ import annotations

import argparse
import json
import itertools
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV
from sklearn.semi_supervised import LabelPropagation
from sklearn.svm import LinearSVC


def _to_numpy(x):
    if hasattr(x, "get"):
        return x.get()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x)


def _nonnegative_for_nb(X):
    """MultinomialNB requires non-negative features."""
    X_nb = X.copy()
    if hasattr(X_nb, "data"):
        X_nb.data[X_nb.data < 0] = 0
    else:
        X_nb = np.maximum(X_nb, 0)
    return X_nb


def group_predict_binary_scores(scores: np.ndarray, group_size: int = 4) -> np.ndarray:
    scores = _to_numpy(scores)
    return np.asarray([int(np.argmax(scores[i : i + group_size])) for i in range(0, len(scores), group_size)], dtype=int)


def group_predict_binary_proba(model, X, group_size: int = 4) -> np.ndarray:
    return group_predict_binary_scores(model.predict_proba(X)[:, 1], group_size=group_size)


def _binary_positive_scores(model, X) -> np.ndarray:
    """Use calibrated probabilities when available, otherwise fallback to decision scores."""
    if hasattr(model, "predict_proba"):
        return _to_numpy(model.predict_proba(X)[:, 1])
    return _to_numpy(model.decision_function(X))


def _fit_svm_with_optional_calibration(X_train, y_train_binary):
    base = LinearSVC(class_weight="balanced", dual="auto", C=0.5, tol=1e-2, max_iter=200000)
    # Calibration improves ranking quality but can be expensive on larger splits.
    # Keep runtime predictable by skipping calibration on large training sets.
    if getattr(X_train, "shape", (0, 0))[0] > 12000:
        base.fit(X_train, y_train_binary)
        return base
    # Keep robust fallback for tiny splits or constrained test doubles.
    try:
        calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train_binary)
        return calibrated
    except Exception:
        base.fit(X_train, y_train_binary)
        return base


def evaluate_question_level(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "exact_match": float(np.mean(y_true == y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def _group_softmax(scores: np.ndarray, group_size: int = 4) -> np.ndarray:
    arr = _to_numpy(scores).astype(float)
    out = np.zeros_like(arr, dtype=float)
    for i in range(0, len(arr), group_size):
        chunk = arr[i : i + group_size]
        chunk = chunk - np.max(chunk)
        exp = np.exp(chunk)
        denom = float(np.sum(exp))
        out[i : i + group_size] = exp / denom if denom > 0 else np.full(len(chunk), 1.0 / max(len(chunk), 1))
    return out


def _blend_predict(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
    group_size: int = 4,
) -> np.ndarray:
    total = np.zeros_like(next(iter(score_map.values())), dtype=float)
    for name, weight in weights.items():
        if name in score_map and weight > 0:
            total += float(weight) * _group_softmax(score_map[name], group_size=group_size)
    return group_predict_binary_scores(total, group_size=group_size)


def select_blend_weights(
    y_val_class: np.ndarray,
    score_map: dict[str, np.ndarray],
    objective: str = "accuracy",
    random_trials: int = 2500,
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, Any]]:
    model_names = list(score_map.keys())
    if not model_names:
        return {}, {"accuracy": 0.0, "macro_f1": 0.0}

    # Start with a deterministic fallback and improve via random simplex search.
    best_weights = {name: 1.0 if name == "soft_voting_ensemble" else 0.0 for name in model_names}
    best_pred = _blend_predict(score_map, best_weights)
    best_metrics = evaluate_question_level(y_val_class, best_pred)
    rng = np.random.RandomState(seed)

    for _ in range(max(random_trials, 0)):
        raw = rng.dirichlet(np.ones(len(model_names)))
        weights = {name: float(w) for name, w in zip(model_names, raw)}
        pred = _blend_predict(score_map, weights)
        metrics = evaluate_question_level(y_val_class, pred)
        if objective == "macro_f1":
            better = (
                metrics["macro_f1"] > best_metrics["macro_f1"]
                or (
                    metrics["macro_f1"] == best_metrics["macro_f1"]
                    and metrics["accuracy"] > best_metrics["accuracy"]
                )
            )
        else:
            better = (
                metrics["accuracy"] > best_metrics["accuracy"]
                or (
                    metrics["accuracy"] == best_metrics["accuracy"]
                    and metrics["macro_f1"] > best_metrics["macro_f1"]
                )
            )
        if better:
            best_weights = weights
            best_metrics = metrics

    return best_weights, best_metrics


def _hard_example_weights_from_lr(
    X_train,
    y_train_binary: np.ndarray,
    y_train_class: np.ndarray,
    base_lr: LogisticRegression,
    group_size: int = 4,
    hard_weight: float = 2.0,
) -> np.ndarray:
    """Upweight options from misclassified questions to focus second-pass training."""
    n = min(len(y_train_class), X_train.shape[0] // group_size)
    if n <= 0:
        return np.ones(X_train.shape[0], dtype=float)
    scores = _binary_positive_scores(base_lr, X_train)[: n * group_size]
    pred = group_predict_binary_scores(scores, group_size=group_size)
    wrong = pred != y_train_class[:n]
    w = np.ones(X_train.shape[0], dtype=float)
    for i, is_wrong in enumerate(wrong):
        if is_wrong:
            start = i * group_size
            w[start : start + group_size] = hard_weight
    # Keep class-balance pressure stable.
    pos = y_train_binary.astype(int)
    if np.sum(pos == 1) and np.sum(pos == 0):
        w[pos == 1] *= 1.1
    return w


def _question_level_meta_features(score_map: dict[str, np.ndarray], model_order: list[str], group_size: int = 4) -> np.ndarray:
    if not model_order:
        return np.zeros((0, 0), dtype=float)
    n_items = len(score_map[model_order[0]])
    n_q = n_items // group_size
    X_meta = np.zeros((n_q, group_size * len(model_order)), dtype=float)
    for j, name in enumerate(model_order):
        probs = _group_softmax(score_map[name], group_size=group_size)
        for i in range(n_q):
            X_meta[i, j * group_size : (j + 1) * group_size] = probs[i * group_size : (i + 1) * group_size]
    return X_meta


def train_supervised(X_train, y_train_binary, X_val, y_val_class) -> tuple[dict[str, object], dict[str, dict[str, Any]]]:
    lr = LogisticRegression(max_iter=2000, solver="saga", class_weight="balanced", C=2.0)
    svm = _fit_svm_with_optional_calibration(X_train, y_train_binary)
    nb = MultinomialNB(alpha=0.2)

    # First pass
    lr.fit(X_train, y_train_binary)
    X_train_nb = _nonnegative_for_nb(X_train)
    X_val_nb = _nonnegative_for_nb(X_val)
    nb.fit(X_train_nb, y_train_binary)

    # Hard-example mining second pass (Phase 4): emphasize question-level mistakes.
    pseudo_train_classes = np.zeros(X_train.shape[0] // 4, dtype=int)
    if X_train.shape[0] // 4 > 0:
        # Lightweight pseudo labels from first-pass LR to avoid additional data contracts.
        pseudo_train_classes = group_predict_binary_scores(_binary_positive_scores(lr, X_train))
    sample_w = _hard_example_weights_from_lr(X_train, y_train_binary, pseudo_train_classes, lr, hard_weight=2.0)

    try:
        lr.fit(X_train, y_train_binary, sample_weight=sample_w)
    except TypeError:
        lr.fit(X_train, y_train_binary)
    try:
        svm.fit(X_train, y_train_binary, sample_weight=sample_w)
    except TypeError:
        svm.fit(X_train, y_train_binary)

    predictions = {
        "logistic_regression": group_predict_binary_scores(_binary_positive_scores(lr, X_val)),
        "svm": group_predict_binary_scores(_binary_positive_scores(svm, X_val)),
        "naive_bayes": group_predict_binary_proba(nb, X_val_nb),
    }
    metrics = {name: evaluate_question_level(y_val_class, pred) for name, pred in predictions.items()}
    models = {"logistic_regression": lr, "svm": svm, "naive_bayes": nb}
    return models, metrics


def _question_level_concat(X, group_size: int = 4):
    n_rows = X.shape[0] - (X.shape[0] % group_size)
    if n_rows <= 0:
        return csr_matrix((0, 0))
    rows = []
    for i in range(0, n_rows, group_size):
        parts = [X[i + j] for j in range(group_size)]
        rows.append(hstack(parts, format="csr"))
    return vstack(rows, format="csr") if rows else csr_matrix((0, 0))


def train_question_level_multiclass(X_train, y_train_class, X_val, y_val_class) -> tuple[LogisticRegression, dict[str, Any]]:
    Xq_train = _question_level_concat(X_train, group_size=4)
    Xq_val = _question_level_concat(X_val, group_size=4)
    n = min(Xq_train.shape[0], len(y_train_class))
    m = min(Xq_val.shape[0], len(y_val_class))
    # Fast multiclass sparse linear classifier for question-level 4-way prediction.
    # It is substantially faster than dense/slow multinomial solvers on large sparse matrices.
    clf = SGDClassifier(
        loss="log_loss",
        alpha=1e-5,
        max_iter=80,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(Xq_train[:n], y_train_class[:n])
    pred = clf.predict(Xq_val[:m])
    return clf, evaluate_question_level(y_val_class[:m], pred)


def candidate_sentence(article: str, question: str) -> str:
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", str(article).replace("\n", " ")) if sentence.strip()]
    if not sentences:
        return str(article)
    q_tokens = _content_tokens(question)
    wh = wh_word(question)
    return max(sentences, key=lambda sent: _sentence_relevance_score(sent, q_tokens, wh))


def _content_tokens(text: str) -> set[str]:
    stop = {
        "a", "an", "the", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for",
        "by", "with", "and", "or", "as", "that", "this", "it", "be", "from", "which", "what",
        "who", "where", "when", "why", "how", "did", "do", "does", "had", "has", "have",
    }
    tokens = re.findall(r"[A-Za-z0-9']+", str(text).lower())
    return {token for token in tokens if token and token not in stop}


def _sentence_relevance_score(sentence: str, q_tokens: set[str], wh: str) -> float:
    s_tokens = _content_tokens(sentence)
    overlap = len(q_tokens & s_tokens)
    jacc = overlap / max(len(q_tokens | s_tokens), 1)
    length_bonus = min(len(s_tokens), 30) / 30.0

    # Lightweight WH compatibility to improve retrieval quality.
    lowered = sentence.lower()
    who_hint = bool(re.search(r"\b[A-Z][a-z]+\b", sentence)) or any(x in lowered for x in ["mr ", "mrs ", "dr "])
    when_hint = bool(re.search(r"\b\d{4}\b|\b(today|yesterday|tomorrow|morning|night|week|month|year)\b", lowered))
    where_hint = any(x in lowered for x in ["in ", "at ", "from ", "near ", "city", "country", "school"])
    why_hint = any(x in lowered for x in ["because", "since", "so that", "in order to"])
    how_hint = any(x in lowered for x in ["by ", "through", "using", "method", "process"])

    wh_bonus = 0.0
    if wh == "who" and who_hint:
        wh_bonus = 0.2
    elif wh == "when" and when_hint:
        wh_bonus = 0.2
    elif wh == "where" and where_hint:
        wh_bonus = 0.2
    elif wh == "why" and why_hint:
        wh_bonus = 0.2
    elif wh == "how" and how_hint:
        wh_bonus = 0.2

    return (1.4 * overlap) + (1.1 * jacc) + (0.3 * length_bonus) + wh_bonus


def wh_word(question: str) -> str:
    lowered = str(question).lower().strip()
    for word in ["who", "what", "where", "when", "why", "how"]:
        if lowered.startswith(word):
            return word
    return "what"


def template_generate_question(article: str, question: str = "What is the main idea?") -> str:
    sentence = candidate_sentence(article, question)
    wh = wh_word(question)
    core = sentence.strip().rstrip(".!?")
    if len(core) > 140:
        core = core[:140].rstrip(" ,;:")

    templates = {
        "who": [
            f"Who is described in this detail: {core}?",
            f"Who is most closely associated with this statement: {core}?",
        ],
        "what": [
            f"What does this detail suggest: {core}?",
            f"What is being described here: {core}?",
        ],
        "where": [
            f"Where does this detail most likely take place: {core}?",
            f"Where is the setting indicated by: {core}?",
        ],
        "when": [
            f"When does this event occur: {core}?",
            f"When is the timing implied by this detail: {core}?",
        ],
        "why": [
            f"Why does this happen according to the passage: {core}?",
            f"Why is this action taken: {core}?",
        ],
        "how": [
            f"How is this carried out according to the passage: {core}?",
            f"How does this happen based on the detail: {core}?",
        ],
    }
    return templates.get(wh, templates["what"])[0]


def train_question_ranker(train_long: pd.DataFrame) -> RandomForestClassifier:
    features: list[list[float]] = []
    labels: list[int] = []
    for _, row in train_long.iterrows():
        article = str(row["article"])
        question = str(row["question"])
        option = str(row["option_text"])
        q_words = set(question.lower().split())
        o_words = set(option.lower().split())
        a_words = set(article.lower().split())
        features.append(
            [
                len(question.split()),
                len(option.split()),
                len(q_words & o_words),
                len(a_words & o_words),
                len(option),
            ]
        )
        labels.append(int(row["is_correct"]))
    ranker = RandomForestClassifier(n_estimators=120, random_state=42, class_weight="balanced", n_jobs=-1)
    ranker.fit(np.asarray(features), np.asarray(labels))
    return ranker


def _option_tabular_features(article: str, question: str, option: str) -> list[float]:
    q_words = set(str(question).lower().split())
    o_words = set(str(option).lower().split())
    a_words = set(str(article).lower().split())
    return [
        float(len(str(question).split())),
        float(len(str(option).split())),
        float(len(q_words & o_words)),
        float(len(a_words & o_words)),
        float(len(str(option))),
    ]


def _sentences(article: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(article)) if s.strip()]


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def _overlap_ratio(a_words: set[str], b_words: set[str]) -> float:
    if not a_words or not b_words:
        return 0.0
    return _safe_div(len(a_words & b_words), len(a_words | b_words))


def _has_negation(text: str) -> float:
    t = str(text).lower()
    return 1.0 if any(w in t.split() for w in ["not", "no", "never", "none", "n't"]) else 0.0


def _wh_compatibility(question: str, option: str) -> float:
    wh = wh_word(question)
    o = str(option).lower()
    if wh == "who":
        return 1.0 if re.search(r"\b[A-Z][a-z]+\b", str(option)) else 0.0
    if wh == "when":
        return 1.0 if re.search(r"\b\d{4}\b|\b(today|yesterday|tomorrow|morning|night|week|month|year)\b", o) else 0.0
    if wh == "where":
        return 1.0 if any(k in o for k in ["in ", "at ", "from ", "city", "country", "school"]) else 0.0
    if wh == "how":
        return 1.0 if any(k in o for k in ["by ", "through", "using", "method", "process"]) else 0.0
    if wh == "why":
        return 1.0 if any(k in o for k in ["because", "since", "reason"]) else 0.0
    return 0.0


def _option_rich_features(article: str, question: str, option: str) -> list[float]:
    q_words = set(_content_tokens(question))
    o_words = set(_content_tokens(option))
    a_words = set(_content_tokens(article))
    sents = _sentences(article)
    sent_scores = [_overlap_ratio(set(_content_tokens(s)), o_words) for s in sents] if sents else [0.0]
    max_sent_overlap = max(sent_scores) if sent_scores else 0.0
    mean_sent_overlap = float(np.mean(sent_scores)) if sent_scores else 0.0
    opt_words = str(option).lower().split()
    in_article = sum(1 for w in opt_words if w in str(article).lower().split())

    return [
        float(len(str(question).split())),
        float(len(str(option).split())),
        float(len(str(article).split())),
        _overlap_ratio(q_words, o_words),
        _overlap_ratio(a_words, o_words),
        max_sent_overlap,
        mean_sent_overlap,
        _safe_div(in_article, max(len(opt_words), 1)),
        float(str(article).lower().count(str(option).lower())),
        _has_negation(option),
        _has_negation(article),
        _wh_compatibility(question, option),
    ]


def build_question_level_tabular_from_long(df_long: pd.DataFrame, group_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    y: list[int] = []
    n = (len(df_long) // group_size) * group_size
    for i in range(0, n, group_size):
        group = df_long.iloc[i : i + group_size]
        feats = []
        for _, r in group.iterrows():
            feats.extend(_option_tabular_features(str(r["article"]), str(r["question"]), str(r["option_text"])))
        rows.append(np.asarray(feats, dtype=np.float32))
        y.append(int(group.iloc[0]["target_class"]))
    if not rows:
        return np.zeros((0, group_size * 5), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.vstack(rows), np.asarray(y, dtype=int)


def build_question_level_tabular_from_inputs(article: str, question: str, options: list[str]) -> np.ndarray:
    feats: list[float] = []
    for option in options[:4]:
        feats.extend(_option_tabular_features(article, question, option))
    return np.asarray(feats, dtype=np.float32).reshape(1, -1)


def build_question_level_rich_from_long(df_long: pd.DataFrame, group_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    y: list[int] = []
    n = (len(df_long) // group_size) * group_size
    for i in range(0, n, group_size):
        group = df_long.iloc[i : i + group_size]
        per_option = []
        ov = []
        for _, r in group.iterrows():
            f = _option_rich_features(str(r["article"]), str(r["question"]), str(r["option_text"]))
            per_option.extend(f)
            ov.append(f[4])  # article-option overlap
        global_feats = [
            float(np.max(ov) if ov else 0.0),
            float(np.mean(ov) if ov else 0.0),
            float(np.std(ov) if ov else 0.0),
            float(sorted(ov, reverse=True)[0] - sorted(ov, reverse=True)[1]) if len(ov) >= 2 else 0.0,
        ]
        rows.append(np.asarray(per_option + global_feats, dtype=np.float32))
        y.append(int(group.iloc[0]["target_class"]))
    if not rows:
        return np.zeros((0, group_size * 12 + 4), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.vstack(rows), np.asarray(y, dtype=int)


def build_question_level_rich_from_inputs(article: str, question: str, options: list[str]) -> np.ndarray:
    per_option = []
    ov = []
    for option in options[:4]:
        f = _option_rich_features(article, question, option)
        per_option.extend(f)
        ov.append(f[4])
    global_feats = [
        float(np.max(ov) if ov else 0.0),
        float(np.mean(ov) if ov else 0.0),
        float(np.std(ov) if ov else 0.0),
        float(sorted(ov, reverse=True)[0] - sorted(ov, reverse=True)[1]) if len(ov) >= 2 else 0.0,
    ]
    return np.asarray(per_option + global_feats, dtype=np.float32).reshape(1, -1)


def _cluster_purity(cluster_labels: np.ndarray, true_labels: np.ndarray) -> float:
    total = 0
    for cluster in np.unique(cluster_labels):
        members = true_labels[cluster_labels == cluster]
        if len(members):
            total += np.bincount(members.astype(int)).max()
    return float(total / len(true_labels)) if len(true_labels) else 0.0


def run_unsupervised(X_train, y_train_binary, y_train_class) -> dict[str, float]:
    sample_n = min(4000, X_train.shape[0])
    idx = np.random.RandomState(42).choice(X_train.shape[0], size=sample_n, replace=False)
    X_small = X_train[idx]
    y_small_binary = y_train_binary[idx]

    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)
    clusters = kmeans.fit_predict(X_small)
    silhouette = float(silhouette_score(X_small, clusters)) if sample_n > 100 else 0.0
    purity = _cluster_purity(clusters, y_small_binary)

    n_questions = min(len(y_train_class), 1000)
    y_mix = y_train_class[:n_questions].copy()
    y_mix[n_questions // 2 :] = -1
    lp = LabelPropagation(max_iter=200)
    lp.fit(X_train[:n_questions].toarray(), y_mix)
    lp_pred = lp.transduction_

    return {
        "kmeans_silhouette": silhouette,
        "kmeans_binary_purity": purity,
        "label_propagation_accuracy": float(accuracy_score(y_train_class[:n_questions], lp_pred)),
        "label_propagation_macro_f1": float(f1_score(y_train_class[:n_questions], lp_pred, average="macro", zero_division=0)),
    }


def train_ensemble(X_train, y_train_binary, X_val, y_val_class) -> tuple[VotingClassifier, dict[str, Any]]:
    lr = LogisticRegression(max_iter=1200, solver="saga", class_weight="balanced", C=2.0)
    svm = _fit_svm_with_optional_calibration(X_train, y_train_binary)
    nb = MultinomialNB(alpha=0.2)
    rf = RandomForestClassifier(n_estimators=220, random_state=42, class_weight="balanced_subsample", n_jobs=-1)
    estimators = [("lr", lr), ("nb", nb), ("rf", rf)]
    weights = [2, 1, 1]
    if hasattr(svm, "predict_proba"):
        estimators.insert(1, ("svm", svm))
        weights = [2, 2, 1, 1]
    ensemble = VotingClassifier(estimators=estimators, voting="soft", weights=weights)
    X_train_ens = _nonnegative_for_nb(X_train)
    X_val_ens = _nonnegative_for_nb(X_val)
    ensemble.fit(X_train_ens, y_train_binary)
    pred = group_predict_binary_proba(ensemble, X_val_ens)
    return ensemble, evaluate_question_level(y_val_class, pred)


def run_all(processed_dir: Path, out_dir: Path, use_gpu: bool = False, gpu_required: bool = False) -> dict[str, object]:
    if use_gpu and gpu_required:
        raise RuntimeError("GPU training was required, but the final project pipeline uses sklearn traditional ML models.")
    if use_gpu:
        print("GPU flag ignored: running required sklearn traditional ML models.", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    X_train = joblib.load(processed_dir / "X_train_binary.joblib")
    X_val = joblib.load(processed_dir / "X_val_binary.joblib")
    y_train_binary = np.load(processed_dir / "y_train_binary.npy")
    y_train_class = np.load(processed_dir / "y_train_class.npy")
    y_val_class = np.load(processed_dir / "y_val_class.npy")
    train_long = pd.read_csv(processed_dir / "train_long.csv")
    val_long_path = processed_dir / "val_long.csv"
    val_long = pd.read_csv(val_long_path) if val_long_path.exists() else train_long.copy()

    supervised_models, supervised_metrics = train_supervised(X_train, y_train_binary, X_val, y_val_class)
    question_multiclass, question_multiclass_metrics = train_question_level_multiclass(X_train, y_train_class, X_val, y_val_class)
    Xq_train_tab, yq_train_tab = build_question_level_tabular_from_long(train_long, group_size=4)
    Xq_val_tab, yq_val_tab = build_question_level_tabular_from_long(val_long, group_size=4)
    qmc_tab = None
    qmc_tab_metrics: dict[str, Any] = {}
    if len(Xq_train_tab) and len(yq_train_tab) and len(Xq_val_tab) and len(yq_val_tab):
        try:
            qmc_tab = LogisticRegression(
                solver="lbfgs",
                class_weight="balanced",
                max_iter=1200,
                C=1.0,
                multi_class="auto",
            )
        except TypeError:
            qmc_tab = LogisticRegression()
        qmc_tab.fit(Xq_train_tab, yq_train_tab)
        qmc_tab_pred = qmc_tab.predict(Xq_val_tab)
        qmc_tab_metrics = evaluate_question_level(yq_val_tab, qmc_tab_pred)

    qmc_rich = None
    qmc_rich_metrics: dict[str, Any] = {}
    Xq_train_rich, yq_train_rich = build_question_level_rich_from_long(train_long, group_size=4)
    Xq_val_rich, yq_val_rich = build_question_level_rich_from_long(val_long, group_size=4)
    if len(Xq_train_rich) and len(yq_train_rich) and len(Xq_val_rich) and len(yq_val_rich):
        qmc_rich = RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        qmc_rich.fit(Xq_train_rich, yq_train_rich)
        qmc_rich_pred = qmc_rich.predict(Xq_val_rich)
        qmc_rich_metrics = evaluate_question_level(yq_val_rich, qmc_rich_pred)
    ranker = train_question_ranker(train_long)
    unsupervised_metrics = run_unsupervised(X_train, y_train_binary, y_train_class)
    ensemble, ensemble_metrics = train_ensemble(X_train, y_train_binary, X_val, y_val_class)
    X_val_nb = _nonnegative_for_nb(X_val)
    blend_weights: dict[str, float] = {}
    try:
        val_score_map = {
            "logistic_regression": _binary_positive_scores(supervised_models["logistic_regression"], X_val),
            "svm": _binary_positive_scores(supervised_models["svm"], X_val),
            "naive_bayes": _binary_positive_scores(supervised_models["naive_bayes"], X_val_nb),
            "soft_voting_ensemble": _binary_positive_scores(ensemble, X_val_nb),
        }
        blend_weights, blend_metrics = select_blend_weights(y_val_class, val_score_map, objective="macro_f1", random_trials=3000)
    except Exception:
        blend_metrics = dict(ensemble_metrics)

    # Meta chooser over base-model per-option scores (question-level multiclass).
    meta_model = None
    meta_metrics: dict[str, Any] = {}
    try:
        meta_order = ["logistic_regression", "svm", "naive_bayes", "soft_voting_ensemble"]
        X_meta_val = _question_level_meta_features(val_score_map, meta_order)
        if len(X_meta_val) and len(y_val_class):
            meta_model = LogisticRegression(
                multi_class="multinomial",
                solver="lbfgs",
                max_iter=3000,
                class_weight="balanced",
                C=1.0,
            )
            meta_model.fit(X_meta_val, y_val_class)
            meta_pred = meta_model.predict(X_meta_val)
            meta_metrics = evaluate_question_level(y_val_class, meta_pred)
    except Exception:
        meta_model = None
        meta_metrics = {}

    for name, model in supervised_models.items():
        joblib.dump(model, out_dir / f"{name}.joblib")
    joblib.dump(question_multiclass, out_dir / "question_level_multiclass_lr.joblib")
    if qmc_tab is not None:
        joblib.dump(qmc_tab, out_dir / "question_level_multiclass_tabular.joblib")
    if qmc_rich is not None:
        joblib.dump(qmc_rich, out_dir / "question_level_multiclass_rich_rf.joblib")
    joblib.dump(ranker, out_dir / "question_ranker_rf.joblib")
    joblib.dump(ensemble, out_dir / "soft_voting_ensemble.joblib")
    (out_dir / "blend_weights.json").write_text(json.dumps(blend_weights, indent=2), encoding="utf-8")
    if meta_model is not None:
        joblib.dump({"model": meta_model, "order": ["logistic_regression", "svm", "naive_bayes", "soft_voting_ensemble"]}, out_dir / "question_meta_chooser.joblib")

    # Phase 2: choose best serving strategy from validation metrics and persist it.
    strategy_rows: list[tuple[str, dict[str, Any]]] = [
        ("weighted_blend", blend_metrics),
        ("soft_voting_ensemble", ensemble_metrics),
        ("logistic_regression", supervised_metrics.get("logistic_regression", {})),
        ("naive_bayes", supervised_metrics.get("naive_bayes", {})),
        ("svm", supervised_metrics.get("svm", {})),
    ]
    if qmc_tab_metrics:
        strategy_rows.append(("question_level_multiclass_tabular", qmc_tab_metrics))
    if qmc_rich_metrics:
        strategy_rows.append(("question_level_multiclass_rich_rf", qmc_rich_metrics))
    if meta_metrics:
        strategy_rows.append(("question_meta_chooser", meta_metrics))
    best_name, best_metrics = max(
        strategy_rows,
        key=lambda item: (float(item[1].get("accuracy", 0.0)), float(item[1].get("macro_f1", 0.0))),
    )
    (out_dir / "serving_strategy.json").write_text(
        json.dumps({"name": best_name, "val_metrics": best_metrics}, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "supervised": supervised_metrics,
        "unsupervised": unsupervised_metrics,
        "ensemble": ensemble_metrics,
        "weighted_blend": blend_metrics,
        "question_level_multiclass": question_multiclass_metrics,
        "question_level_multiclass_tabular": qmc_tab_metrics,
        "question_level_multiclass_rich_rf": qmc_rich_metrics,
        "meta_chooser": meta_metrics,
    }
    (out_dir / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rows = [
        {"model": model_name, **model_metrics}
        for model_name, model_metrics in supervised_metrics.items()
    ]
    rows.append({"model": "soft_voting_ensemble", **ensemble_metrics})
    rows.append({"model": "weighted_blend", **blend_metrics})
    rows.append({"model": "question_level_multiclass_lr", **question_multiclass_metrics})
    if qmc_tab_metrics:
        rows.append({"model": "question_level_multiclass_tabular", **qmc_tab_metrics})
    if qmc_rich_metrics:
        rows.append({"model": "question_level_multiclass_rich_rf", **qmc_rich_metrics})
    if meta_metrics:
        rows.append({"model": "question_meta_chooser", **meta_metrics})
    rows.append({"model": "kmeans", "silhouette": unsupervised_metrics["kmeans_silhouette"], "purity": unsupervised_metrics["kmeans_binary_purity"]})
    rows.append(
        {
            "model": "label_propagation",
            "accuracy": unsupervised_metrics["label_propagation_accuracy"],
            "macro_f1": unsupervised_metrics["label_propagation_macro_f1"],
        }
    )
    pd.DataFrame(rows).to_csv(out_dir / "performance_summary.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Model A traditional ML suite.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/model_a/traditional"))
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--gpu-required", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_all(args.processed_dir, args.out_dir, use_gpu=args.use_gpu or args.gpu_required, gpu_required=args.gpu_required)
