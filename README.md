# AL2002 Lab Project - Intelligent Reading Comprehension and Quiz Generation

This repository implements the required RACE reading-comprehension system:

- **Model A:** question generation and answer verification with traditional ML.
- **Model B:** distractor generation and graduated hint generation with traditional ML.
- **UI:** four-screen Streamlit app that wires both models together.

## Required Dataset

Place the RACE CSV files in:

```text
data/raw/train.csv
data/raw/val.csv
data/raw/test.csv
```

If your validation file is named `dev.csv`, copy it to `data/raw/val.csv`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Full Pipeline

Fast local smoke run:

```bash
python scripts/run_pipeline.py --train-rows 200 --val-rows 50 --test-rows 50 --vectorizer-min-df 1 --vectorizer-max-features 1000 --fit-text-sample-size 1000
```

Course-scale run:

```bash
python scripts/run_pipeline.py --train-rows 4000 --val-rows 1000 --test-rows 1000
```

Full-size run:

```bash
python scripts/run_pipeline.py --full-size
```

## Individual Steps

```bash
python scripts/make_eda_notebook.py
python scripts/run_eda.py
python src/preprocessing.py
python src/model_a_train.py
python src/evaluate.py
python src/model_b_train.py
python src/model_b_evaluate.py
python src/inference.py
python scripts/build_final_report.py
```

## Run UI

```bash
python -m streamlit run ui/app.py
```

The app includes:

1. Article Input
2. Question and Answer Quiz View
3. Graduated Hint Panel
4. Developer Analytics Dashboard

## Project Structure

```text
data/raw/                 Original RACE CSV files
data/processed/           Generated feature matrices
models/model_a/traditional/
models/model_a/neural/
models/model_b/traditional/
models/model_b/neural/
src/preprocessing.py
src/model_a_train.py
src/model_b_train.py
src/inference.py
src/evaluate.py
ui/app.py
notebooks/EDA.ipynb
tests/test_inference.py
report/final_report.pdf
```

## Main Outputs

- `reports/eda_summary.json`
- `reports/test_metrics.json`
- `reports/hyperparameter_tuning.json`
- `reports/generation_metrics.json`
- `reports/model_b_training_metrics.json`
- `reports/model_b_metrics.json`
- `reports/inference_demo.json`
- `report/final_report.pdf`

## Rubric Evaluation (Generation)

For text generation evaluation/reporting, use:

- BLEU
- ROUGE (ROUGE-1/ROUGE-2/ROUGE-L)
- METEOR

Run:

```bash
python src/evaluate_generation.py
```

Output:

- `reports/generation_metrics.json`

## Notes

The primary feature representation is binary one-hot/bag-of-words via `CountVectorizer(binary=True)`, with handcrafted lexical features and cosine similarity. TF-IDF remains available as an optional preprocessing mode.
