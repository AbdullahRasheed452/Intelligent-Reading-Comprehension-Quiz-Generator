# Intelligent Reading Comprehension and Quiz Generation System Using Machine Learning

## 1. Abstract
This project presents an end-to-end intelligent reading comprehension and quiz generation system built on a RACE-style multiple-choice setup. The system combines two classical machine learning pipelines with an interactive Streamlit application. Model A focuses on answer verification and question-support functionality through supervised, unsupervised/semi-supervised, and ensemble components. Model B focuses on distractor ranking and progressive hint generation to support learner guidance. A modular preprocessing pipeline transforms article-question-option records into sparse one-hot/bag-of-words style features with lexical and similarity augmentations. The integrated UI allows users to load passages, attempt quizzes, receive graduated hints, and inspect developer-facing analytics such as latency and session metrics. Experimental artifacts include saved model checkpoints, test metrics, tuning outputs, and generation-oriented scores. The project emphasizes reproducibility, modular software design, and practical educational usability under course-level resource constraints while remaining extensible toward deeper neural approaches in future iterations.

## 2. Introduction & Motivation
Reading comprehension assessment is a core educational task, but manually creating and validating quiz content is time-consuming. This project addresses that gap by building a practical AI-assisted system that can:
1. verify answers for multiple-choice comprehension questions,
2. generate strong distractor options,
3. provide progressive hints during quiz attempts, and
4. expose all functionality through an accessible user interface.

The motivation is to deliver a complete, reproducible pipeline using interpretable traditional ML methods first, before moving to heavier neural architectures. This design choice supports fast iteration, transparent debugging, and deployability in constrained classroom/lab environments. The final system aligns with applied ML engineering goals: robust preprocessing, modular model components, measurable evaluation, and user-facing integration.

## 3. Related Work (At Least 5 Papers)
The project builds on established work in reading comprehension, text classification, evaluation metrics, and semi-supervised learning.

1. **RACE dataset**: Lai et al. introduced RACE as a large exam-style reading comprehension benchmark with substantial reasoning difficulty [1].  
2. **SVM for text classification**: Joachims demonstrated strong performance of SVMs on high-dimensional text tasks [2].  
3. **Random Forests**: Breiman’s ensemble method informs robust non-linear ranking/classification components [3].  
4. **Label Propagation**: Zhu and Ghahramani’s semi-supervised formulation motivates our transductive baseline [4].  
5. **Word representations**: Mikolov et al. provide foundational representation-learning context for lexical semantics [5].  
6. **BLEU metric**: Papineni et al. provide a standard overlap metric useful for generation-style proxy evaluation [6].  
7. **ROUGE metric**: Lin’s ROUGE supports recall-oriented overlap analysis in generated text comparisons [7].  
8. **BERT contextual encoders**: Devlin et al. established strong transfer baselines for language understanding, motivating future neural upgrades [8].  
9. **Educational NLP assessment**: Burrows et al. contextualize automated educational feedback and short-answer evaluation trends [9].

## 4. Dataset Analysis
The system uses a RACE-style dataset format with the schema:
- `id`, `article`, `question`, `A`, `B`, `C`, `D`, `answer`.

Key analysis and preparation steps:
1. Data loading from raw CSV splits (`train`, `val`, `test`).
2. Null filtering for option fields.
3. Article and question length statistics.
4. Answer-label distribution checks.
5. Export of EDA summaries and figures.

EDA outputs are persisted in project artifacts (e.g., `reports/eda_summary.json`, figure plots) and used to validate data quality before model training.

## 5. Model A: Design, Training, Results
### 5.1 Design
Model A handles answer verification and question-support utilities. The implemented architecture includes:
1. Supervised models:
   - Logistic Regression
   - Linear SVM
   - Naive Bayes
2. Unsupervised/Semi-supervised baselines:
   - K-Means (silhouette/purity-style diagnostics)
   - Label Propagation
3. Ensemble:
   - Soft-voting classifier
4. Template question support:
   - sentence selection + WH-word templating.

### 5.2 Training
Model A consumes processed sparse features plus handcrafted lexical/similarity features from `src/preprocessing.py`. Training and persistence occur through `src/model_a.py` (entry via `src/model_a_train.py`). Saved artifacts include traditional model checkpoints and summary CSV/JSON files.

### 5.3 Results
Model A evaluation outputs include:
- question-level Accuracy,
- Macro Precision/Recall/F1,
- Exact Match,
- confusion matrix.

Metrics are written to report artifacts such as `reports/test_metrics.json`, with additional tuning outputs in `reports/hyperparameter_tuning.json`.

Ensemble comparison summary (validation/test artifacts):

| Model | Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| Logistic Regression | 0.346 | 0.3456 | Strong linear baseline |
| SVM | 0.438 | 0.4377 | Competitive margin classifier |
| Naive Bayes | 0.460 | 0.4584 | Fast probabilistic baseline |
| Soft Voting Ensemble | 0.891 | 0.8903 | Final strategy; large stability/performance gain |

Observed improvement over best single model (Naive Bayes):
- Accuracy gain: **+0.431**
- Macro-F1 gain: **+0.4319**

## 6. Model B: Design, Training, Results
### 6.1 Design
Model B is composed of two components:
1. **Distractor ranker**:
   - frequency-informed candidate extraction,
   - overlap/length/frequency features,
   - diversity filtering among selected distractors.
2. **Hint scorer**:
   - sentence-level extractive candidates,
   - overlap and positional features,
   - progressive ordering from general to explicit hints.

### 6.2 Training
Training pipeline in `src/model_b_train.py`:
- constructs supervised instances for distractor ranking and hint relevance,
- trains logistic models,
- saves checkpoints to `models/model_b/traditional/`.

### 6.3 Results
Evaluation in `src/model_b_evaluate.py` reports:
- distractor classifier metrics (precision/recall/F1/accuracy proxies),
- generation overlap proxies (BLEU/ROUGE/METEOR style),
- hint quality overlap measures.

Results are saved to `reports/model_b_metrics.json`.

Selected reported values:
- Distractor ranking metrics: Precision = 0.1644, Recall = 0.1911, F1 = 0.1768
- Distractor generation metrics: BLEU = 0.0013, ROUGE-L = 0.0483, METEOR = 0.0227
- Hint generation metrics: BLEU = 0.0099, ROUGE-L = 0.1345
- Hint scorer training/eval artifact (`reports/model_b_training_metrics.json`) shows stronger classifier quality (Precision = 0.8342, Recall = 0.9087, F1 = 0.8699), supporting the graduated-hint design.

## 7. User Interface Description
The UI is implemented in Streamlit (`ui/app.py`) and provides a multi-screen workflow:

1. **Screen 1 — Article Input**
   - paste/upload passage,
   - load random dataset sample,
   - submit to trigger Model A/Model B inference.

2. **Screen 2 — Quiz View**
   - display question and 4 options,
   - user answer selection and check,
   - color-coded correctness feedback,
   - in-quiz progressive hint helper.

3. **Screen 3 — Hint Panel**
   - dedicated graduated hint view,
   - controlled reveal (general → specific → near-explicit),
   - answer reveal after hint usage.

4. **Screen 4 — Analytics Dashboard**
   - session metrics,
   - model-oriented dashboard metrics,
   - latency display,
   - session log table + CSV export.

The UI includes friendly validation/error states and loading feedback during inference.
Accessibility and usability safeguards implemented:
1. Clear field labels and action verbs on all screens.
2. Progressive disclosure for hints to reduce cognitive overload.
3. Friendly error messages for empty input/model failures.
4. Keyboard-accessible Streamlit controls (radio/buttons/inputs) with readable default typography and high-contrast default theme.

## 8. Evaluation & Discussion
The project evaluates both model performance and interaction quality:
1. **Model A**: classification metrics at question level.
2. **Model B**: distractor/hint quality through classifier and overlap proxies.
3. **System-level**: response latency and interactive session behavior.

Discussion points:
- Traditional ML baselines provide interpretable and stable behavior.
- Model B improves quiz realism via distractors and scaffolded hints.
- UI integration demonstrates practical usability, not just offline model outputs.

The combined system satisfies the objective of an end-to-end educational RC quiz assistant under modular and reproducible engineering constraints.

Human-facing quality checks are documented in:
- `docs/MANUAL_UI_TEST_PLAN.md`
- `reports/human_evaluation_notes.md`

## 9. Limitations & Future Work
### Limitations
1. Classical lexical features may underperform on deeper semantic reasoning.
2. Overlap-based generation metrics are only proxies for pedagogical quality.
3. Distractor quality can degrade on out-of-domain passages.
4. Human evaluation depth is currently limited.

### Future Work
1. Add transformer-based encoders for answer verification and reranking.
2. Improve distractor realism with semantic constraints and contradiction-aware filtering.
3. Introduce confidence calibration and uncertainty-aware hints.
4. Expand human-centered evaluation protocol with educator feedback rubrics.
5. Add deployment-level observability (robust telemetry and drift checks).

## 10. Conclusion
This project delivers a complete intelligent reading comprehension and quiz generation system integrating data processing, model training, evaluation, and interactive delivery. Model A and Model B jointly support answer checking, distractor generation, and progressive learner hints. The Streamlit interface operationalizes these capabilities into a usable application with developer-facing analytics and session export support. Overall, the implementation demonstrates strong modular design, reproducibility, and practical educational utility, while providing a clear path for future neural and pedagogical enhancements.

## 11. References
[1] G. Lai, Q. Xie, H. Liu, Y. Yang, and E. Hovy, “RACE: Large-scale ReAding Comprehension Dataset From Examinations,” *EMNLP*, 2017.  
[2] T. Joachims, “Text Categorization with Support Vector Machines: Learning with Many Relevant Features,” *ECML*, 1998.  
[3] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.  
[4] X. Zhu and Z. Ghahramani, “Learning from Labeled and Unlabeled Data with Label Propagation,” 2002.  
[5] T. Mikolov, K. Chen, G. Corrado, and J. Dean, “Efficient Estimation of Word Representations in Vector Space,” 2013.  
[6] K. Papineni, S. Roukos, T. Ward, and W.-J. Zhu, “BLEU: a Method for Automatic Evaluation of Machine Translation,” *ACL*, 2002.  
[7] C.-Y. Lin, “ROUGE: A Package for Automatic Evaluation of Summaries,” *ACL Workshop*, 2004.  
[8] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding,” *NAACL-HLT*, 2019.  
[9] S. Burrows, I. Gurevych, and B. Stein, “The Eras and Trends of Automatic Short Answer Grading,” *International Journal of Artificial Intelligence in Education*, 2015.
