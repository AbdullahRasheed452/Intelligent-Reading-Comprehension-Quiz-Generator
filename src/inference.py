"""Unified inference API wiring Model A and Model B together."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

try:
    from src.model_a import template_generate_question, build_question_level_tabular_from_inputs, build_question_level_rich_from_inputs
    from src.model_b_inference import run_inference as run_model_b_inference
    from src.preprocessing import build_long_format, clean_text, transform_with_features
except ModuleNotFoundError:
    from model_a import template_generate_question, build_question_level_tabular_from_inputs, build_question_level_rich_from_inputs
    from model_b_inference import run_inference as run_model_b_inference
    from preprocessing import build_long_format, clean_text, transform_with_features

LOGGER = logging.getLogger("inference")
logging.basicConfig(level=logging.INFO)

OPTION_LABELS = ["A", "B", "C", "D"]


def _to_numpy(x):
    if hasattr(x, "get"):
        return x.get()
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x)


def _score_model(model, X, kind: str) -> np.ndarray:
    if kind == "proba":
        return _to_numpy(model.predict_proba(X)[:, 1])
    return _to_numpy(model.decision_function(X))


def _argmax_label(scores: np.ndarray) -> tuple[str, int]:
    index = int(np.argmax(scores))
    return OPTION_LABELS[index], index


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


def _blend_scores(score_map: dict[str, list[float]], weights: dict[str, float]) -> np.ndarray:
    first = next(iter(score_map.values()))
    total = np.zeros(len(first), dtype=float)
    for name, weight in weights.items():
        if name in score_map and weight > 0:
            total += float(weight) * _group_softmax(np.asarray(score_map[name], dtype=float))
    return total


class InferenceEngine:
    """Loads persisted artifacts and exposes Model A + Model B inference calls."""

    def __init__(
        self,
        processed_dir: Path = Path("data/processed"),
        model_a_dir: Path = Path("models/model_a/traditional"),
    ) -> None:
        artifacts_path = processed_dir / "feature_artifacts.joblib"
        if not artifacts_path.exists():
            raise FileNotFoundError(f"Missing preprocessing artifact: {artifacts_path}. Run preprocessing first.")
        self.artifacts = joblib.load(artifacts_path)
        self.vectorizer = self.artifacts["vectorizer"]
        self.model_a_dir = model_a_dir
        self.models = self._load_model_a_models(model_a_dir)
        self.blend_weights = self._load_blend_weights(model_a_dir)
        self.serving_strategy = self._load_serving_strategy(model_a_dir)
        self.meta_chooser = self._load_meta_chooser(model_a_dir)
        self.question_multiclass = self._load_question_multiclass(model_a_dir)
        self.question_multiclass_tabular = self._load_question_multiclass_tabular(model_a_dir)
        self.question_multiclass_rich = self._load_question_multiclass_rich(model_a_dir)

    @staticmethod
    def _load_model_a_models(model_dir: Path) -> dict[str, tuple[object, str]]:
        specs = {
            "logistic_regression": model_dir / "logistic_regression.joblib",
            "svm": model_dir / "svm.joblib",
            "naive_bayes": model_dir / "naive_bayes.joblib",
            "soft_voting_ensemble": model_dir / "soft_voting_ensemble.joblib",
        }
        loaded: dict[str, tuple[object, str]] = {}
        missing_required: list[str] = []
        for name, path in specs.items():
            if path.exists():
                model = joblib.load(path)
                kind = "proba" if hasattr(model, "predict_proba") else "decision"
                loaded[name] = (model, kind)
            elif name in {"logistic_regression", "svm"}:
                missing_required.append(str(path))
        if missing_required:
            raise FileNotFoundError(
                "Missing required Model A artifact(s): "
                + ", ".join(missing_required)
                + ". Run `python src/model_a_train.py`."
            )
        return loaded

    @staticmethod
    def _load_blend_weights(model_dir: Path) -> dict[str, float]:
        path = model_dir / "blend_weights.json"
        if not path.exists():
            return {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            # Backward-compatible alias map for older tuning artifacts.
            aliases = {
                "lr": "logistic_regression",
                "logreg": "logistic_regression",
                "nb": "naive_bayes",
                "rf": "soft_voting_ensemble",
                "ensemble": "soft_voting_ensemble",
            }
            normalized: dict[str, float] = {}
            for k, v in loaded.items():
                key = aliases.get(str(k), str(k))
                normalized[key] = normalized.get(key, 0.0) + float(v)
            return normalized
        except Exception:
            return {}

    @staticmethod
    def _load_meta_chooser(model_dir: Path):
        path = model_dir / "question_meta_chooser.joblib"
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:
            return None

    @staticmethod
    def _load_serving_strategy(model_dir: Path) -> str:
        path = model_dir / "serving_strategy.json"
        if not path.exists():
            return "weighted_blend"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return str(data.get("name", "weighted_blend"))
        except Exception:
            return "weighted_blend"

    @staticmethod
    def _load_question_multiclass(model_dir: Path):
        path = model_dir / "question_level_multiclass_lr.joblib"
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:
            return None

    @staticmethod
    def _load_question_multiclass_tabular(model_dir: Path):
        path = model_dir / "question_level_multiclass_tabular.joblib"
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:
            return None

    @staticmethod
    def _load_question_multiclass_rich(model_dir: Path):
        path = model_dir / "question_level_multiclass_rich_rf.joblib"
        if not path.exists():
            return None
        try:
            return joblib.load(path)
        except Exception:
            return None

    @staticmethod
    def _question_level_concat(X):
        if X.shape[0] < 4:
            return None
        return hstack([X[0], X[1], X[2], X[3]], format="csr")

    def _build_features(self, article: str, question: str, options: list[str]):
        if len(options) != 4:
            raise ValueError("Model A verification requires exactly four options.")
        row = {
            "id": "inference_item",
            "article": article,
            "question": question,
            "A": options[0],
            "B": options[1],
            "C": options[2],
            "D": options[3],
            "answer": "A",
        }
        long_df = build_long_format(pd.DataFrame([row]), negatives_per_question=None)
        X, _ = transform_with_features(long_df, self.vectorizer)
        return X

    def generate_quiz(self, article: str, fallback_question: str = "What is the main idea?") -> dict[str, Any]:
        start = time.time()
        question = template_generate_question(article, fallback_question)
        return {"question": question, "inference_time_seconds": round(time.time() - start, 3)}

    def verify_answer(self, article: str, question: str, selected_option: str, options: list[str]) -> dict[str, Any]:
        start = time.time()
        X = self._build_features(article, question, options)
        model_scores: dict[str, list[float]] = {}
        for name, (model, kind) in self.models.items():
            model_scores[name] = _score_model(model, X, kind).astype(float).tolist()

        strategy = self.serving_strategy

        if strategy == "question_level_multiclass_rich_rf" and self.question_multiclass_rich is not None:
            Xrich = build_question_level_rich_from_inputs(article, question, options)
            pred_idx = int(self.question_multiclass_rich.predict(Xrich)[0])
            combined = np.zeros(len(OPTION_LABELS), dtype=float)
            combined[pred_idx] = 1.0
        elif strategy == "question_level_multiclass_tabular" and self.question_multiclass_tabular is not None:
            Xtab = build_question_level_tabular_from_inputs(article, question, options)
            pred_idx = int(self.question_multiclass_tabular.predict(Xtab)[0])
            combined = np.zeros(len(OPTION_LABELS), dtype=float)
            combined[pred_idx] = 1.0
        elif strategy == "question_meta_chooser" and self.meta_chooser is not None:
            order = [name for name in self.meta_chooser.get("order", []) if name in model_scores]
            if order:
                vec = np.zeros((1, len(order) * len(OPTION_LABELS)), dtype=float)
                for j, name in enumerate(order):
                    arr = _group_softmax(np.asarray(model_scores[name], dtype=float), group_size=4)
                    vec[0, j * len(OPTION_LABELS) : (j + 1) * len(OPTION_LABELS)] = arr[: len(OPTION_LABELS)]
                pred_idx = int(self.meta_chooser["model"].predict(vec)[0])
                combined = np.zeros(len(OPTION_LABELS), dtype=float)
                combined[pred_idx] = 1.0
            elif self.blend_weights:
                combined = _blend_scores(model_scores, self.blend_weights)
            else:
                combined = np.asarray(model_scores.get("soft_voting_ensemble", [0, 0, 0, 0]), dtype=float)
        elif self.blend_weights:
            combined = _blend_scores(model_scores, self.blend_weights)
            # Guard against alias/key mismatch producing all-zero blends.
            if not np.isfinite(combined).all() or float(np.sum(np.abs(combined))) == 0.0:
                if "soft_voting_ensemble" in model_scores:
                    combined = np.asarray(model_scores["soft_voting_ensemble"], dtype=float)
                elif "logistic_regression" in model_scores:
                    combined = np.asarray(model_scores["logistic_regression"], dtype=float)
                else:
                    combined = np.zeros(len(OPTION_LABELS), dtype=float)
        elif "soft_voting_ensemble" in model_scores:
            combined = np.asarray(model_scores["soft_voting_ensemble"], dtype=float)
        elif self.question_multiclass_rich is not None:
            Xrich = build_question_level_rich_from_inputs(article, question, options)
            pred_idx = int(self.question_multiclass_rich.predict(Xrich)[0])
            combined = np.zeros(len(OPTION_LABELS), dtype=float)
            combined[pred_idx] = 1.0
        elif self.question_multiclass_tabular is not None:
            Xtab = build_question_level_tabular_from_inputs(article, question, options)
            pred_idx = int(self.question_multiclass_tabular.predict(Xtab)[0])
            combined = np.zeros(len(OPTION_LABELS), dtype=float)
            combined[pred_idx] = 1.0
        elif self.question_multiclass is not None:
            Xq = self._question_level_concat(X)
            if Xq is not None:
                pred_idx = int(self.question_multiclass.predict(Xq)[0])
                combined = np.zeros(len(OPTION_LABELS), dtype=float)
                combined[pred_idx] = 1.0
            elif self.meta_chooser is not None:
                order = [name for name in self.meta_chooser.get("order", []) if name in model_scores]
                if order:
                    vec = np.zeros((1, len(order) * len(OPTION_LABELS)), dtype=float)
                    for j, name in enumerate(order):
                        arr = _group_softmax(np.asarray(model_scores[name], dtype=float), group_size=4)
                        vec[0, j * len(OPTION_LABELS) : (j + 1) * len(OPTION_LABELS)] = arr[: len(OPTION_LABELS)]
                    pred_idx = int(self.meta_chooser["model"].predict(vec)[0])
                    combined = np.zeros(len(OPTION_LABELS), dtype=float)
                    combined[pred_idx] = 1.0
                elif self.blend_weights:
                    combined = _blend_scores(model_scores, self.blend_weights)
                elif "soft_voting_ensemble" in model_scores:
                    combined = np.asarray(model_scores["soft_voting_ensemble"], dtype=float)
                else:
                    combined = np.zeros(len(OPTION_LABELS), dtype=float)
            else:
                combined = np.zeros(len(OPTION_LABELS), dtype=float)
        elif self.meta_chooser is not None:
            order = [name for name in self.meta_chooser.get("order", []) if name in model_scores]
            if order:
                vec = np.zeros((1, len(order) * len(OPTION_LABELS)), dtype=float)
                for j, name in enumerate(order):
                    arr = _group_softmax(np.asarray(model_scores[name], dtype=float), group_size=4)
                    vec[0, j * len(OPTION_LABELS) : (j + 1) * len(OPTION_LABELS)] = arr[: len(OPTION_LABELS)]
                pred_idx = int(self.meta_chooser["model"].predict(vec)[0])
                combined = np.zeros(len(OPTION_LABELS), dtype=float)
                combined[pred_idx] = 1.0
            elif self.blend_weights:
                combined = _blend_scores(model_scores, self.blend_weights)
            elif "soft_voting_ensemble" in model_scores:
                combined = np.asarray(model_scores["soft_voting_ensemble"], dtype=float)
            else:
                combined = np.zeros(len(OPTION_LABELS), dtype=float)
        else:
            # Fallback without ensemble artifact:
            # majority vote over per-model question-level argmax to avoid cross-model
            # score-scale mismatch (e.g., SVM/LR decision_function magnitudes differ).
            per_model_preds = []
            for scores in model_scores.values():
                pred_label, _ = _argmax_label(np.asarray(scores, dtype=float))
                per_model_preds.append(pred_label)

            vote_counts = {label: per_model_preds.count(label) for label in OPTION_LABELS}
            max_votes = max(vote_counts.values()) if vote_counts else 0
            tied = [label for label, count in vote_counts.items() if count == max_votes]

            if len(tied) == 1:
                chosen = tied[0]
            else:
                # Tie-break by average rank position across models (lower is better).
                rank_scores = {label: 0.0 for label in tied}
                for scores in model_scores.values():
                    arr = np.asarray(scores, dtype=float)
                    order = np.argsort(-arr)  # descending
                    for r, idx in enumerate(order):
                        label = OPTION_LABELS[int(idx)]
                        if label in rank_scores:
                            rank_scores[label] += r
                chosen = sorted(rank_scores.items(), key=lambda kv: kv[1])[0][0]

            combined = np.zeros(len(OPTION_LABELS), dtype=float)
            combined[OPTION_LABELS.index(chosen)] = 1.0
        predicted_label, predicted_index = _argmax_label(combined)
        selected_label = selected_option if selected_option in OPTION_LABELS else OPTION_LABELS[options.index(selected_option)]

        return {
            "predicted_correct_option": predicted_label,
            "predicted_correct_text": options[predicted_index],
            "selected_option": selected_label,
            "selected_text": options[OPTION_LABELS.index(selected_label)],
            "is_selected_correct": bool(predicted_label == selected_label),
            "model_scores": model_scores,
            "inference_time_seconds": round(time.time() - start, 3),
        }

    def generate_distractors_and_hints(self, article: str, question: str, correct_answer: str) -> dict[str, Any]:
        return run_model_b_inference(article, question, correct_answer)

    def generate_full_quiz(self, article: str, question: str, correct_answer: str) -> dict[str, Any]:
        start = time.time()
        model_b = self.generate_distractors_and_hints(article, question, correct_answer)
        options = [correct_answer] + model_b["distractors"][:3]
        return {
            "question": question,
            "options": options,
            "correct_answer": correct_answer,
            "distractors": model_b["distractors"],
            "hints": model_b["hints"],
            "latency_seconds": round(time.time() - start, 3),
        }


def simple_hints(article: str, question: str, correct_answer: str) -> dict[str, Any]:
    question_tokens = set(clean_text(question).split())
    sentences = [sentence.strip() for sentence in str(article).split(".") if sentence.strip()]
    ranked = sorted(sentences, key=lambda sent: len(question_tokens & set(clean_text(sent).split())), reverse=True)
    return {
        "hints": (ranked + ["Read the passage carefully.", "Focus on key details.", "The answer is in the passage."])[:3],
        "guidance": f"Focus on evidence related to: {correct_answer}",
    }


def demo_run(processed_dir: Path, model_a_dir: Path) -> dict[str, Any]:
    engine = InferenceEngine(processed_dir=processed_dir, model_a_dir=model_a_dir)
    article = "Ali studied daily for weeks. He revised old mistakes and practiced carefully before the exam."
    question = "What best describes Ali's preparation?"
    options = ["Ali ignored his studies", "Ali prepared consistently", "Ali skipped the exam", "Ali changed schools"]
    return {
        "quiz": engine.generate_quiz(article, question),
        "verify": engine.verify_answer(article, question, "B", options),
        "model_b": engine.generate_distractors_and_hints(article, question, "Ali prepared consistently"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a unified inference smoke demo.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=Path("models/model_a/traditional"))
    parser.add_argument("--output", type=Path, default=Path("reports/inference_demo.json"))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = demo_run(args.processed_dir, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    LOGGER.info("Inference demo complete: %s", args.output)
