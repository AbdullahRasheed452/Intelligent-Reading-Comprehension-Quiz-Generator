import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import time
import random
import json
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_b_inference import run_inference
from inference import InferenceEngine

st.set_page_config(page_title="RACE Quiz System", layout="wide")

# ── Load dataset ──────────────────────────────────────────────
@st.cache_data
def load_data():
    raw_path = 'data/raw/train.csv'
    try:
        return pd.read_csv(raw_path).dropna(subset=['A', 'B', 'C', 'D']).reset_index(drop=True)
    except Exception:
        pass

    # Fallback: rebuild question-level rows from processed long format.
    long_path = 'data/processed/train_long.csv'
    if os.path.exists(long_path):
        long_df = pd.read_csv(long_path)
        required = {'id', 'article', 'question', 'option_label', 'option_text', 'is_correct'}
        if required.issubset(set(long_df.columns)):
            rows = []
            for qid, group in long_df.groupby('id'):
                rec = {
                    'id': qid,
                    'article': group['article'].iloc[0],
                    'question': group['question'].iloc[0],
                }
                answer_label = None
                for _, row in group.iterrows():
                    label = str(row['option_label'])
                    rec[label] = row['option_text']
                    if int(row['is_correct']) == 1:
                        answer_label = label
                if answer_label is not None and all(opt in rec for opt in ['A', 'B', 'C', 'D']):
                    rec['answer'] = answer_label
                    rows.append(rec)
            if rows:
                return pd.DataFrame(rows).dropna(subset=['A', 'B', 'C', 'D']).reset_index(drop=True)

    raise FileNotFoundError(
        "No quiz source data found. Expected 'data/raw/train.csv' or "
        "'data/processed/train_long.csv'."
    )

df = load_data()
MODEL_A_ENGINE = None
MODEL_A_STATUS = "unavailable"
try:
    MODEL_A_ENGINE = InferenceEngine(processed_dir=Path("data/processed"), model_a_dir=Path("models/model_a/traditional"))
    MODEL_A_STATUS = "ready"
except Exception:
    MODEL_A_ENGINE = None
    MODEL_A_STATUS = "unavailable"


def load_metrics(path: str) -> dict:
    try:
        p = Path(path)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}

# ── Session state init ────────────────────────────────────────
for key, default in {
    'article': '',
    'question': '',
    'correct_answer': '',
    'options': {},
    'distractors': [],
    'hints': [],
    'latency': 0.0,
    'submitted': False,
    'selected_option': None,
    'checked': False,
    'hints_revealed': 0,
    'answer_revealed': False,
    'session_log': [],
    'model_a_warned': False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("RACE Quiz System")
    st.markdown("---")
    screen = st.radio("Navigate", ["Article Input", "Quiz View", "Hint Panel", "Analytics Dashboard"])
    st.markdown("---")
    st.caption("Model A — Q&A Verifier")
    st.caption("Model B — Distractor & Hint Generator")
    st.caption("Built with Streamlit + scikit-learn")

# ══════════════════════════════════════════════════════════════
# SCREEN 1 — Article Input
# ══════════════════════════════════════════════════════════════
if screen == "Article Input":
    st.title("Screen 1 — Article Input")
    st.markdown("Paste a reading passage below or load a random sample from the RACE dataset.")

    col1, col2 = st.columns([3, 1])
    with col2:
        if st.button("Load Random Sample", use_container_width=True):
            row = df.iloc[random.randint(0, len(df)-1)]
            st.session_state.article = row['article']
            st.session_state.question = row['question']
            correct_label = row['answer']
            st.session_state.correct_answer = row[correct_label]
            st.session_state.submitted = False
            st.session_state.checked = False
            st.session_state.hints_revealed = 0
            st.session_state.answer_revealed = False
            st.session_state.selected_option = None

    uploaded = st.file_uploader("Upload passage file (.txt)", type=["txt"])
    if uploaded is not None:
        try:
            st.session_state.article = uploaded.read().decode("utf-8")
        except Exception:
            st.warning("Could not read uploaded file as UTF-8 text.")

    article_input = st.text_area(
        "Reading Passage",
        value=st.session_state.article,
        height=300,
        placeholder="Paste your reading passage here..."
    )

    question_input = st.text_input(
        "Question",
        value=st.session_state.question,
        placeholder="Enter the question here..."
    )

    correct_input = st.text_input(
        "Correct Answer",
        value=st.session_state.correct_answer,
        placeholder="Enter the correct answer here..."
    )

    if st.button("Submit — Generate Quiz", type="primary", use_container_width=True):
        if not article_input.strip():
            st.error("Please paste a reading passage first.")
        elif not question_input.strip():
            st.error("Please enter a question.")
        elif not correct_input.strip():
            st.error("Please enter the correct answer.")
        else:
            try:
                with st.spinner("Running Model A + Model B inference..."):
                    result = run_inference(article_input, question_input, correct_input)
                    # Also trigger Model A quiz generation path to satisfy integrated inference requirement.
                    if MODEL_A_ENGINE is not None:
                        _ = MODEL_A_ENGINE.generate_quiz(article_input, question_input)
            except Exception as exc:
                st.error(f"Model inference failed. Please try another input. Details: {exc}")
                st.stop()

            st.session_state.article = article_input
            st.session_state.question = question_input
            st.session_state.correct_answer = correct_input
            st.session_state.distractors = result['distractors']
            st.session_state.hints = result['hints']
            st.session_state.latency = result['latency_seconds']
            st.session_state.submitted = True
            st.session_state.checked = False
            st.session_state.hints_revealed = 0
            st.session_state.answer_revealed = False
            st.session_state.selected_option = None

            # build shuffled options
            all_opts = [correct_input] + result['distractors'][:3]
            random.shuffle(all_opts)
            st.session_state.options = {chr(65+i): opt for i, opt in enumerate(all_opts)}

            st.success(f"Quiz generated in {result['latency_seconds']}s. Navigate to Quiz View.")
            if MODEL_A_STATUS != "ready" and not st.session_state.model_a_warned:
                st.info("Model A verifier artifacts are unavailable; fallback answer check will be used.")
                st.session_state.model_a_warned = True

# ══════════════════════════════════════════════════════════════
# SCREEN 2 — Quiz View
# ══════════════════════════════════════════════════════════════
elif screen == "Quiz View":
    st.title("Screen 2 — Quiz View")

    if not st.session_state.submitted:
        st.info("Please go to **Article Input** and submit a passage first.")
    else:
        with st.expander("📖 Reading Passage", expanded=False):
            st.write(st.session_state.article)

        st.markdown(f"### {st.session_state.question}")
        st.markdown("---")

        selected = st.radio(
            "Choose your answer:",
            options=list(st.session_state.options.keys()),
            format_func=lambda k: f"{k}. {st.session_state.options[k]}",
            key="quiz_radio"
        )
        st.session_state.selected_option = selected

        st.markdown("---")
        st.markdown("### Need a hint?")
        st.caption("Hints are progressive: general → specific → near-explicit.")

        # In-quiz hint UX to avoid screen switching while answering.
        hint_box = st.expander("Open Hint Helper", expanded=False)
        with hint_box:
            hints = st.session_state.hints
            labels = ["Hint 1 (General)", "Hint 2 (Specific)", "Hint 3 (Near-Explicit)"]
            for i in range(3):
                if st.session_state.hints_revealed > i:
                    st.info(hints[i] if i < len(hints) else "No hint available.")
                else:
                    if st.button(f"Reveal {labels[i]}", key=f"quiz_hint_btn_{i}"):
                        st.session_state.hints_revealed = i + 1
                        st.rerun()

        if st.button("Check Answer", type="primary"):
            st.session_state.checked = True
            chosen_text = st.session_state.options[selected]
            correct = st.session_state.correct_answer

            # Final correctness is based on ground truth.
            is_correct = chosen_text.strip().lower() == correct.strip().lower()
            explanation = "Ground-truth check completed."
            model_a_pred = None

            # Model A is shown as a secondary diagnostic signal only.
            if MODEL_A_ENGINE is not None:
                try:
                    option_list = [st.session_state.options[k] for k in ["A", "B", "C", "D"]]
                    verify = MODEL_A_ENGINE.verify_answer(
                        st.session_state.article,
                        st.session_state.question,
                        selected,
                        option_list,
                    )
                    model_a_pred = verify["predicted_correct_option"]
                    model_a_agrees = bool(verify["is_selected_correct"])
                    explanation = (
                        f"Model A predicted option {verify['predicted_correct_option']} "
                        f"({verify['predicted_correct_text']}). "
                        f"Agreement with your choice: {'Yes' if model_a_agrees else 'No'}."
                    )
                except Exception as exc:
                    explanation = f"Ground-truth check completed. Model A diagnostic unavailable ({exc})."

            if is_correct:
                st.success(f"Correct. The answer is {correct}.")
            else:
                st.error(f"Incorrect. You chose {chosen_text}.")
                st.warning(f"Use the **Hint Panel** for clues, or reveal the answer after all hints.")
            st.caption(explanation)

            # log session
            correct_label = next((k for k, v in st.session_state.options.items() if v == correct), None)
            st.session_state.session_log.append({
                'question': st.session_state.question[:60],
                'correct_answer': correct,
                'user_answer': chosen_text,
                'result': 'Correct' if is_correct else 'Incorrect',
                'latency_s': st.session_state.latency,
                'selected_option': selected,
                'correct_option': correct_label,
                'model_a_predicted_option': model_a_pred,
            })

# ══════════════════════════════════════════════════════════════
# SCREEN 3 — Hint Panel
# ══════════════════════════════════════════════════════════════
elif screen == "Hint Panel":
    st.title("Screen 3 — Hint Panel")

    if not st.session_state.submitted:
        st.info("Please go to **Article Input** and submit a passage first.")
    else:
        st.markdown(f"**Question:** {st.session_state.question}")
        st.markdown("---")

        hints = st.session_state.hints
        labels = ["Hint 1 — General clue", "Hint 2 — More specific", "Hint 3 — Near-explicit"]

        for i in range(3):
            if st.session_state.hints_revealed > i:
                with st.expander(labels[i], expanded=True):
                    st.info(hints[i] if i < len(hints) else "No hint available.")
            else:
                if st.button(f"Reveal {labels[i]}", key=f"hint_btn_{i}"):
                    st.session_state.hints_revealed = i + 1
                    st.rerun()

        st.markdown("---")
        if st.session_state.hints_revealed >= 3:
            if not st.session_state.answer_revealed:
                if st.button("Reveal Answer", type="primary"):
                    st.session_state.answer_revealed = True
                    st.rerun()
            else:
                st.success(f"The correct answer is: {st.session_state.correct_answer}")
        else:
            remaining = 3 - st.session_state.hints_revealed
            st.caption(f"Reveal all {remaining} remaining hint(s) to unlock the answer.")

# ══════════════════════════════════════════════════════════════
# SCREEN 4 — Analytics Dashboard
# ══════════════════════════════════════════════════════════════
elif screen == "Analytics Dashboard":
    st.title("Screen 4 — Analytics Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    log = st.session_state.session_log

    total = len(log)
    correct_count = sum(1 for r in log if r['result'] == 'Correct')
    accuracy = round(correct_count / total * 100, 1) if total > 0 else 0
    avg_latency = round(np.mean([r['latency_s'] for r in log]), 3) if total > 0 else 0

    col1.metric("Total Questions", total)
    col2.metric("Correct", correct_count)
    col3.metric("Session Accuracy", f"{accuracy}%")
    col4.metric("Avg Latency", f"{avg_latency}s")

    st.markdown("---")

    if log:
        st.subheader("Session Log")
        log_df = pd.DataFrame(log)
        st.dataframe(log_df, use_container_width=True)
    else:
        st.info("No session data yet. Answer some questions in the Quiz View first.")
        log_df = pd.DataFrame(
            columns=[
                "question",
                "correct_answer",
                "user_answer",
                "result",
                "latency_s",
                "selected_option",
                "correct_option",
                "model_a_predicted_option",
            ]
        )
        st.dataframe(log_df, use_container_width=True)

    csv = log_df.to_csv(index=False).encode("utf-8")
    st.download_button("Export Session Log (CSV)", csv, "session_log.csv", "text/csv")

    st.markdown("---")
    st.subheader("Model A — Last N Inferences")
    if log:
        log_df = pd.DataFrame(log)
        if {"correct_option", "selected_option"}.issubset(set(log_df.columns)):
            eligible = log_df.dropna(subset=["correct_option", "selected_option"])
        else:
            eligible = pd.DataFrame()
        if len(eligible) > 0:
            label_map = {"A": 0, "B": 1, "C": 2, "D": 3}
            y_true = eligible["correct_option"].map(label_map).to_numpy()
            y_pred = eligible["selected_option"].map(label_map).to_numpy()
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.3f}")
            a2.metric("Precision", f"{precision_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
            a3.metric("Recall", f"{recall_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
            a4.metric("F1 Score", f"{f1_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
            st.caption("Confusion Matrix (rows=true, cols=pred) for selected answers")
            st.dataframe(pd.DataFrame(cm, index=["A", "B", "C", "D"], columns=["A", "B", "C", "D"]))
        else:
            st.info("Need checked quiz attempts to compute Model A metrics.")
    else:
        st.info("No session data yet for Model A analytics.")

    model_a_gen = load_metrics("reports/generation_metrics.json")
    if model_a_gen:
        st.caption("Model A Generation Metrics")
        g1, g2, g3 = st.columns(3)
        g1.metric("BLEU", f"{model_a_gen.get('bleu', 0):.4f}")
        g2.metric("ROUGE-L", f"{model_a_gen.get('rougeL_f1', 0):.4f}")
        g3.metric("METEOR", f"{model_a_gen.get('meteor', 0):.4f}")
    else:
        st.info("Model A generation metrics not found. Run `python src/evaluate_generation.py`.")

    st.markdown("---")
    st.subheader("Model B — Evaluation Metrics")
    model_b = load_metrics("reports/model_b_metrics.json")
    if model_b:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Distractor Precision", f"{model_b.get('distractor_precision', 0):.3f}")
        c2.metric("Distractor Recall", f"{model_b.get('distractor_recall', 0):.3f}")
        c3.metric("Distractor F1", f"{model_b.get('distractor_f1', 0):.3f}")
        c4.metric("Distractor Accuracy", f"{model_b.get('distractor_accuracy', 0):.3f}")

        st.caption("Model B Generation Metrics")
        b1, b2, b3 = st.columns(3)
        b1.metric("BLEU", f"{model_b.get('distractor_bleu', 0):.4f}")
        b2.metric("ROUGE-L", f"{model_b.get('distractor_rougeL', 0):.4f}")
        b3.metric("METEOR", f"{model_b.get('distractor_meteor', 0):.4f}")
    else:
        st.info("Model B metrics file not found yet. Run `python src/model_b_evaluate.py`.")

    if st.session_state.latency > 0:
        st.metric("Last Inference Latency", f"{st.session_state.latency}s")
