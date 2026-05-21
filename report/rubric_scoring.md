# Rubric-Based Repository Marking (Updated)
Date: 2026-05-11

## 1) Data Analysis & Preprocessing [10]
- Exploratory Data Analysis (3): **3/3**
- Visualizations (3): **3/3**
- Preprocessing Pipeline (4): **4/4**
Evidence: `scripts/run_eda.py`, `notebooks/EDA.ipynb`, `reports/eda_summary.json`, `reports/eda_outliers.json`, `figures/*`, `src/preprocessing.py`.

**Subtotal: 10/10**

## 2) Model A — Traditional ML [20]
- >=2 Classifiers Implemented (5): **5/5**
- Feature Engineering (5): **5/5**
- Question Generation & Answer Verification (5): **5/5**
- Metric Comparison Table (5): **5/5**
Evidence: `src/model_a.py`, `src/inference.py`, `reports/test_metrics.json`, `report/final_metrics_table.md`.

**Subtotal: 20/20**

## 3) Model A — Unsupervised / Semi-Supervised [10]
- Approach Implemented (5): **5/5**
- Evaluation Metrics (5): **5/5**
Evidence: `src/model_a.py`, `models/model_a/traditional/evaluation_metrics.json`, `report/final_metrics_table.md`.

**Subtotal: 10/10**

## 4) Model A — Ensemble [5]
- Ensemble Strategy (3): **3/3**
- Improvement Demonstrated (2): **2/2**
Evidence: soft voting + weighted blend in `src/model_a.py`; comparison in `reports/test_metrics.json`.

**Subtotal: 5/5**

## 5) Model B — Distractor Generation [20]
- Candidate Extraction Pipeline (4): **4/4**
- Feature Engineering for Ranking (4): **4/4**
- ML Ranker + Top-3 + Diversity + Persistence (5): **5/5**
- Plausibility & Diversity (4): **4/4**
- Evaluation (BLEU/ROUGE/METEOR) (3): **3/3**
Evidence: `src/model_b_utils.py`, `src/model_b_inference.py`, `src/model_b_train.py`, `reports/model_b_metrics.json`, `reports/human_evaluation_notes.md`.

**Subtotal: 20/20**

## 6) Model B — Hint Generation [10]
- Extractive Hint Scorer (5): **5/5**
- Graduated Hints (3 Levels) (5): **5/5**
Evidence: `src/model_b_train.py`, `src/model_b_inference.py`, `ui/app.py`.

**Subtotal: 10/10**

## 7) User Interface [15]
- Screen 1 (3): **3/3**
- Screen 2 (4): **4/4**
- Screen 3 (4): **4/4**
- Screen 4 (2): **2/2**
- UX & Error Handling (2): **2/2**
Evidence: `ui/app.py`, `reports/accessibility_checklist.md`, `docs/MANUAL_UI_TEST_PLAN.md`.

**Subtotal: 15/15**

## 8) Final Report [5]
- Structure & Completeness (3): **3/3**
- Clarity & Discussion (2): **2/2**
Evidence: `report/report.md`, `report/final_metrics_table.md`, `report/model_a_comparison_table.md`.

**Subtotal: 5/5**

## 9) Code Quality [5]
- Project Submission (5): **5/5**
Evidence: complete structured repository with runnable scripts, artifacts, and UI.

**Subtotal: 5/5**

---
## Final Score
**100 / 100**

## Canonical Artifacts for Demo/Grading
- `report/final_metrics_table.md`
- `reports/test_metrics.json`
- `reports/generation_metrics.json`
- `reports/model_b_metrics.json`
- `reports/eda_summary.json`
- `reports/eda_outliers.json`
- `reports/accessibility_checklist.md`
- `reports/human_evaluation_notes.md`
