"""Evaluation for Model B distractor and hint generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer

try:
    from src.model_b_inference import run_inference
    from src.model_b_utils import clean_text, load_data, word_overlap
except ModuleNotFoundError:
    from model_b_inference import run_inference
    from model_b_utils import clean_text, load_data, word_overlap


def tokenize(text: str) -> list[str]:
    return str(text).lower().split()


def bleu_score(hypothesis: str, references: list[str]) -> float:
    ref_tokens = [tokenize(ref) for ref in references if str(ref).strip()]
    hyp_tokens = tokenize(hypothesis)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    return float(sentence_bleu(ref_tokens, hyp_tokens, smoothing_function=SmoothingFunction().method1))


def rouge_l_score(hypothesis: str, reference: str) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(str(reference), str(hypothesis))["rougeL"].fmeasure)


def meteor_score_simple(hypothesis: str, reference: str) -> float:
    hyp = set(tokenize(hypothesis))
    ref = set(tokenize(reference))
    if not hyp or not ref:
        return 0.0
    matches = len(hyp & ref)
    precision = matches / len(hyp)
    recall = matches / len(ref)
    if precision + recall == 0:
        return 0.0
    return float((10 * precision * recall) / (recall + 9 * precision))


def _matches_reference(candidate: str, references: list[str], threshold: float = 0.12) -> bool:
    candidate_clean = clean_text(candidate)
    if not candidate_clean:
        return False
    return any(candidate_clean in clean_text(ref) or word_overlap(candidate, ref) >= threshold for ref in references)


def evaluate_model_b(df, n_samples: int = 300) -> dict[str, Any]:
    distractor_bleu: list[float] = []
    distractor_rouge: list[float] = []
    distractor_meteor: list[float] = []
    hint_bleu: list[float] = []
    hint_rouge: list[float] = []

    generated_total = 0
    generated_reference_like = 0
    reference_total = 0
    reference_covered = 0
    not_answer_total = 0
    top1_not_answer = 0

    for _, row in df.head(n_samples).iterrows():
        correct_label = row["answer"]
        correct_text = str(row[correct_label])
        refs = [str(row[option]) for option in ["A", "B", "C", "D"] if option != correct_label]
        result = run_inference(str(row["article"]), str(row["question"]), correct_text)
        generated = [str(item) for item in result["distractors"]]

        reference_total += len(refs)
        matched_refs = set()
        for gen in generated:
            generated_total += 1
            is_not_answer = clean_text(gen) != clean_text(correct_text)
            not_answer_total += int(is_not_answer)
            if _matches_reference(gen, refs):
                generated_reference_like += 1
            for idx, ref in enumerate(refs):
                if _matches_reference(gen, [ref]):
                    matched_refs.add(idx)
            distractor_bleu.append(bleu_score(gen, refs))
            distractor_rouge.append(max(rouge_l_score(gen, ref) for ref in refs))
            distractor_meteor.append(max(meteor_score_simple(gen, ref) for ref in refs))

        if generated and clean_text(generated[0]) != clean_text(correct_text):
            top1_not_answer += 1
        reference_covered += len(matched_refs)

        for hint in result["hints"]:
            hint_bleu.append(bleu_score(str(hint), [str(row["article"])]))
            hint_rouge.append(rouge_l_score(str(hint), str(row["article"])))

    precision = generated_reference_like / generated_total if generated_total else 0.0
    recall = reference_covered / reference_total if reference_total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    def avg(values: list[float]) -> float:
        return round(float(np.mean(values)), 4) if values else 0.0

    return {
        "num_samples": int(min(len(df), n_samples)),
        "distractor_precision": round(float(precision), 4),
        "distractor_recall": round(float(recall), 4),
        "distractor_f1": round(float(f1), 4),
        "distractor_top1_not_answer_accuracy": round(float(top1_not_answer / min(len(df), n_samples)), 4) if len(df) else 0.0,
        "distractor_not_answer_rate": round(float(not_answer_total / generated_total), 4) if generated_total else 0.0,
        "distractor_bleu": avg(distractor_bleu),
        "distractor_rougeL": avg(distractor_rouge),
        "distractor_meteor": avg(distractor_meteor),
        "hint_bleu": avg(hint_bleu),
        "hint_rougeL": avg(hint_rouge),
    }


def main() -> None:
    _, test_df, _ = load_data()
    results = evaluate_model_b(test_df)
    out = Path("reports/model_b_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
