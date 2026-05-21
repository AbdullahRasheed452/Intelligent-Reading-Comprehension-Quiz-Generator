# Presentation Transcript

## Slide 1: Title
Assalam-o-Alaikum everyone. Today we are presenting our project titled **Intelligent Reading Comprehension and Quiz Generation System** built on a RACE-style multiple-choice setting. The system has two major components: Model A for answer verification and Model B for distractor and hint generation. Our focus was to build a reproducible, practical, and explainable ML pipeline.

## Slide 2: Problem Statement
The core problem is: given a passage, a question, and four options, can we identify the correct answer and support quiz quality. We split this into two tasks. First, answer verification using Model A. Second, generation support using Model B, which provides plausible distractors and graduated hints for learners.

## Slide 3: Dataset Explanation
Our dataset follows the RACE schema with `article`, `question`, options `A/B/C/D`, and the gold `answer`. The full EDA summary shows 87,866 rows and 25,135 unique IDs. Average article length is about 275 tokens and question length about 10 tokens. The answer distribution is moderately imbalanced, with class C slightly higher than the others.

## Slide 4: EDA Performed
For EDA, we ran statistical summaries and plotting scripts. We analyzed class frequencies, article and question length distributions, and generated histograms. We also performed outlier analysis and correlation analysis for numeric features, then saved those in report artifacts for reproducibility.

## Slide 5: Statistical Analysis Used
We used descriptive statistics like counts, means, and class distributions. For preprocessing diagnostics, we used IQR-based outlier detection and Pearson correlations among numeric features. For model evaluation, we used question-level verification metrics: Accuracy, Macro F1, and Exact Match. For generation quality, we reported BLEU, ROUGE, and METEOR.

## Slide 6: Interpretation of Statistical Results
The statistics show a hard task with moderate class imbalance and strong cross-option confusion. This means single-model baselines are limited, and combining signals is important. We also saw that overlap-based features help but are not enough for deep semantics, which motivates future transformer-based upgrades.

## Slide 7: Complete Preprocessing Pipeline
Our preprocessing starts from raw CSV splits and transforms question-level rows into option-level long format. Each question becomes four rows, one per option. We then build TF-IDF text features and append handcrafted lexical features like overlap ratios and length features. We save all matrices, labels, metadata, and feature artifacts for reproducibility.

## Slide 8: Model Selection Process
We selected Logistic Regression, SVM, and Naive Bayes because they are strong traditional baselines for sparse text, fast to train, and interpretable. We then added soft-voting and weighted blending to combine complementary error patterns. We also tested question-level models that directly predict among the 4 options.

## Slide 9: Model Training Process
Training uses processed sparse matrices plus engineered features. We train supervised models, unsupervised/semi-supervised components, and ensemble/blend artifacts. We persist all models and metrics to disk. We also added safety checks so inference does not collapse to degenerate predictions when artifacts are inconsistent.

## Slide 10: Model Testing and Evaluation Results
On the current test artifact, weighted blend is our strongest Model A variant with Accuracy 0.342, Macro F1 0.340, and EM 0.342. Base models are lower, around 0.326 to 0.334. This confirms that combining models improves stability and overall verification performance.

## Slide 11: Performance Metrics Interpretation
For Model A, we emphasize Accuracy, Macro F1, and EM. Macro F1 is important because it treats each answer class equally. Confusion matrices show errors are distributed across options, not just one class collapse, indicating a challenging semantic discrimination problem rather than a trivial bias.

## Slide 12: Generation Metrics
For generation-side evaluation, our metrics include BLEU, ROUGE-1/2/L, and METEOR. These overlap-based scores are useful for automatic comparison with references, though they do not fully capture educational usefulness. That is why we also complemented them with human qualitative checks.

## Slide 13: Limitations and Risk Notes
Current limitations include moderate verification accuracy and lexical-feature dependence. We also observed that artifact consistency matters a lot: if preprocessing and model feature spaces mismatch, inference quality drops. We introduced checks and safer fallbacks, but stronger semantic modeling is still needed.

## Slide 14: Conclusion
In conclusion, we delivered a full end-to-end system: EDA, preprocessing, model training, evaluation, and UI integration. Model A provides a complete traditional verification baseline, and Model B adds practical quiz assistance with distractors and hints. The project is reproducible and demo-ready, with clear improvement directions.

## Slide 15: Backup / Repro Commands
These commands in the backup slide let evaluators reproduce preprocessing, training, and evaluation quickly. During demo, we can run or explain each command and show that metrics and artifacts are generated from code, not manually edited.

## Q&A Closing Script
Thank you for listening. We welcome questions on model design choices, evaluation methodology, and how we can extend this to transformer-based multiple-choice systems for higher accuracy.
