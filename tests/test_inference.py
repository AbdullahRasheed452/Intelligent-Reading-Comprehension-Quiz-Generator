from __future__ import annotations

import pandas as pd

from src.preprocessing import build_long_format, clean_text


def test_clean_text_removes_case_and_punctuation():
    assert clean_text("Hello, WORLD!") == "hello world"


def test_build_long_format_keeps_four_options():
    df = pd.DataFrame(
        [
            {
                "id": "x",
                "article": "Ali studied.",
                "question": "What did Ali do?",
                "A": "slept",
                "B": "studied",
                "C": "ran",
                "D": "left",
                "answer": "B",
            }
        ]
    )
    long_df = build_long_format(df, negatives_per_question=None)
    assert len(long_df) == 4
    assert long_df["is_correct"].sum() == 1
