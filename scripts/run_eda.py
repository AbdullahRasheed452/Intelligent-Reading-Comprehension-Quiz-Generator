from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def main() -> None:
    train = pd.read_csv("data/raw/train.csv")
    out_fig = Path("figures")
    out_rep = Path("reports")
    out_fig.mkdir(parents=True, exist_ok=True)
    out_rep.mkdir(parents=True, exist_ok=True)

    stats = {
        "num_rows": int(len(train)),
        "num_unique_ids": int(train["id"].nunique()),
        "answer_distribution": train["answer"].value_counts().to_dict(),
        "article_len_mean": float(train["article"].fillna("").str.split().str.len().mean()),
        "question_len_mean": float(train["question"].fillna("").str.split().str.len().mean()),
    }

    train["article_len"] = train["article"].fillna("").str.split().str.len()
    train["question_len"] = train["question"].fillna("").str.split().str.len()

    plt.figure(figsize=(8, 4))
    sns.histplot(train["article_len"], bins=50)
    plt.title("Article Length Distribution")
    plt.tight_layout()
    plt.savefig(out_fig / "article_length_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(train["question_len"], bins=40)
    plt.title("Question Length Distribution")
    plt.tight_layout()
    plt.savefig(out_fig / "question_length_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=train, x="answer", order=["A", "B", "C", "D"])
    plt.title("Answer Distribution")
    plt.tight_layout()
    plt.savefig(out_fig / "answer_distribution.png", dpi=150)
    plt.close()

    with open(out_rep / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
