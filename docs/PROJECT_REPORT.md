# Intelligent Reading Comprehension and Quiz Generation System  
**Course:** AL2002 Lab Project (BS CS Spring 2026)  
**Team:** Person A (Model A Lead), Person B (Model B & UI Lead)

## Abstract
This project presents an end-to-end intelligent reading comprehension and quiz generation system built on a RACE-style multiple-choice setting. The system combines classical machine learning pipelines with an interactive Streamlit user interface. Model A handles answer verification and quiz-oriented inference, while Model B focuses on distractor and hint generation. The final implementation supports data preprocessing, model training, inference, evaluation, and interactive demonstration in a single codebase. Results indicate that lightweight, interpretable ML methods can deliver a functional and reproducible educational NLP system within course-scale constraints.

## 1. Project Objectives
The project objectives were:
1. Build a complete reading comprehension quiz system using traditional ML methods.
2. Implement a robust preprocessing and feature engineering pipeline for article-question-option data.
3. Develop Model A for answer verification with multiple approaches (supervised, unsupervised/semi-supervised, ensemble).
4. Develop Model B for distractor ranking and graduated hint generation.
5. Integrate models into an inference layer and a multi-screen Streamlit UI.
6. Produce quantitative evaluation outputs and a report-ready artifact set.

## 2. Dataset and Problem Setting
We used a RACE-style multiple-choice reading comprehension dataset with:
- `article`: source passage
- `question`: comprehension question
- `A/B/C/D`: option texts
- `answer`: correct option label

Task framing:
- Model A predicts/verifies the correct option.
- Model B generates plausible distractors and progressive hints for learning support.

## 3. Methodology
### 3.1 Overall Pipeline
The system follows this flow:
1. Data loading and cleaning
2. Feature construction
3. Model training
4. Evaluation
5. Inference and UI integration

### 3.2 Preprocessing and Feature Engineering
Key preprocessing steps include:
- text normalization (lowercasing, punctuation handling)
- conversion to model-ready sparse features
- handcrafted lexical overlap features
- cosine similarity signals
- split handling for train/validation/test

The pipeline is implemented in `src/preprocessing.py` and orchestrated by `scripts/run_pipeline.py`.

### 3.3 Model A (Question-Answer Verification)
Model A includes:
- Logistic Regression
- Linear SVM
- Template-based question generation support
- Unsupervised/Semi-supervised components (K-Means, Label Propagation)
- Soft voting ensemble

Evaluation targets:
- Accuracy
- Macro F1
- Exact Match

### 3.4 Model B (Distractor and Hint Generation)
Model B includes two components:
- Distractor ranker:
  - candidate extraction from article text
  - feature-based ranking with overlap/frequency features
  - diversity control to avoid repetitive distractors
- Hint scorer:
  - sentence-level extraction
  - relevance scoring by overlap and positional features
  - progressive reveal ordering (general to explicit)

## 4. Implementation Details
### 4.1 Repository Structure (Key Files)
- `src/preprocessing.py`: preprocessing + feature pipeline
- `src/model_a.py`: Model A training and artifact generation
- `src/tune.py`: hyperparameter tuning
- `src/evaluate.py`: Model A evaluation
- `src/evaluate_generation.py`: generation-oriented evaluation
- `src/model_b_utils.py`: Model B helper utilities
- `src/model_b_train.py`: Model B training
- `src/model_b_inference.py`: Model B inference
- `src/model_b_evaluate.py`: Model B evaluation
- `ui/app.py`: Streamlit UI (4-screen workflow)
- `scripts/run_pipeline.py`: end-to-end execution

### 4.2 UI Integration
The Streamlit application provides four screens:
1. Article Input (manual text input or random sample)
2. Quiz View (option selection and answer checking)
3. Hint Panel (3 progressive hint levels + reveal)
4. Analytics Dashboard (session accuracy and latency insights)

### 4.3 Reproducibility
The project supports:
- local virtual environment execution
- optional Colab (T4) workflow
- deterministic splits/configurable row limits via CLI arguments

## 5. Results
Generated artifacts indicate successful end-to-end execution:
- `reports/test_metrics.json` (Model A test metrics)
- `reports/hyperparameter_tuning.json` (tuning results)
- `reports/generation_metrics.json` (generation-oriented metrics)
- `reports/model_b_metrics.json` (Model B evaluation)
- `reports/inference_demo.json` (sample inference outputs)

Summary of outcomes:
1. Model A pipeline trains, tunes, and evaluates successfully.
2. Model B produces distractors and hints with measurable quality proxies.
3. The UI supports complete interactive demonstration of system behavior.
4. Inference latency remains suitable for live demo usage.

## 6. Discussion
### 6.1 Strengths
- Fully integrated end-to-end pipeline from raw data to demo UI.
- Interpretable and lightweight ML approach.
- Clear module separation and reusable scripts.
- Practical evaluation and reproducible outputs.

### 6.2 Limitations
- Reliance on classical features may cap semantic generalization.
- Distractor/hint quality is bounded by extractive candidate heuristics.
- Metrics include proxy overlap measures, which may not capture all pedagogical quality aspects.

### 6.3 Future Work
- Add transformer-based encoder baselines.
- Improve distractor realism with semantic similarity constraints.
- Expand human evaluation protocol for educational quality.
- Add richer calibration and confidence-aware feedback in UI.

## 7. Conclusion
This project meets the objective of building a complete intelligent reading comprehension and quiz generation system. The final codebase demonstrates robust preprocessing, multi-model training, evaluation, and a functioning user interface aligned with the project work plan. The implementation is modular, reproducible, and suitable for both technical assessment and live demonstration.

## References
1. Lai, G., Xie, Q., Liu, H., Yang, Y., & Hovy, E. (2017). RACE: Large-scale ReAding Comprehension Dataset From Examinations. *EMNLP*.
2. Joachims, T. (1998). Text Categorization with Support Vector Machines: Learning with Many Relevant Features. *ECML*.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. Zhu, X., & Ghahramani, Z. (2002). Learning from Labeled and Unlabeled Data with Label Propagation.
5. Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). Efficient Estimation of Word Representations in Vector Space.
6. Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL*.
7. Lin, C.-Y. (2004). ROUGE: A Package for Automatic Evaluation of Summaries. *ACL Workshop*.
8. Burrows, S., Gurevych, I., & Stein, B. (2015). The Eras and Trends of Automatic Short Answer Grading. *International Journal of Artificial Intelligence in Education*.
