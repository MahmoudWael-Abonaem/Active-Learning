# Active Machine Learning (Using scikit-activeml Library)

Pool-based Active Learning experiments on classical tabular datasets using **`scikit-activeml`** and **`scikit-learn`**, comparing Uncertainty Sampling, Query-By-Committee (QBC), and Random Sampling across balanced and imbalanced benchmarks.

## Problem Statement

When working with limited labeled tabular data—especially in domains like medical diagnostics—labeling every sample can be costly or slow. This sub-project evaluates how active query strategies improve classifier F1-scores across iterative labeling cycles compared to random sampling, and highlights how severe class imbalance impacts active learning metrics.

## Project Structure

```text
Active Machine Learning (Using scikit-activeml Library)/
├── README.md
├── Presentation.pdf
├── Technical Report.pdf
└── Code/
    ├── Breast Cancer.ipynb
    ├── Health Care Stroke (Imbalanced).ipynb
    └── Wine & IRIS.ipynb
```

## Solution Overview

Each notebook splits the dataset into a small initial labeled set and a large unlabeled pool (marking unlabeled targets with `skactiveml.utils.MISSING_LABEL`), then iteratively queries batches from the unlabeled pool:

1. **Breast Cancer (`Breast Cancer.ipynb`):**
   - **Approach 1 (80% unlabeled split, `SVC(probability=True)`, 25 cycles):** Compares QBC (`KL_divergence`, `vote_entropy`) and Uncertainty Sampling (`entropy`, `margin_sampling`, `least_confident`).
   - **Approach 2 (70% unlabeled split, 30 cycles, batch size 13):** Compares `QueryByCommittee(method='KL_divergence')`, `RandomSampling`, `UncertaintySampling(method='margin_sampling')`, and `UncertaintySampling(method='entropy')`.
2. **Iris & Wine (`Wine & IRIS.ipynb`):**
   - **Approach 1 — Iris (binary `y_true % 2`, 80% unlabeled split, `LabelPropagation`, 25 cycles):** Evaluates QBC (`KL_divergence`, `vote_entropy`) and Uncertainty Sampling (`entropy`, `margin_sampling`, `least_confident`).
   - **Approach 2 — Wine (70% unlabeled split, batch size 10, 12 cycles):** Evaluates `QueryByCommittee(KL_divergence)`, `RandomSampling`, `UncertaintySampling(margin_sampling)`, and `UncertaintySampling(entropy)`.
3. **Healthcare Stroke Prediction (`Health Care Stroke (Imbalanced).ipynb`):**
   - Encodes categorical attributes (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`), splits 72% unlabeled, and runs **16 active learning cycles** using `ParzenWindowClassifier` (Entropy, Random, Least Confident) and `SklearnClassifier(BaggingClassifier(...))` (Query-By-Committee).

## Results & Metrics

### 1. Breast Cancer Dataset (Test F1-Score)

| Approach | Strategy | Initial Test F1 | Final Test F1 |
| :--- | :--- | :---: | :---: |
| **Approach 1** (80% unlabeled, SVC) | **Uncertainty — Margin Sampling** | — | **0.9033** |
| **Approach 1** (80% unlabeled, SVC) | **Uncertainty — Least Confident** | — | **0.9033** |
| **Approach 1** (80% unlabeled, SVC) | **Uncertainty — Entropy** | — | 0.8920 |
| **Approach 1** (80% unlabeled, SVC) | **QBC — Vote Entropy** | — | 0.8410 |
| **Approach 1** (80% unlabeled, SVC) | **QBC — KL Divergence** | — | 0.7227 |
| **Approach 2** (70% unlabeled, batch=13) | **Random Sampling** | 0.7872 | **0.9297** |
| **Approach 2** (70% unlabeled, batch=13) | **Margin Sampling** | 0.7945 | 0.9281 |
| **Approach 2** (70% unlabeled, batch=13) | **QBC — KL Divergence** | 0.7872 | 0.9261 |
| **Approach 2** (70% unlabeled, batch=13) | **Entropy Sampling** | 0.7884 | 0.9234 |

### 2. Iris & Wine Datasets (Test F1-Score)

| Dataset & Setup | Strategy | Initial Test F1 | Final Test F1 |
| :--- | :--- | :---: | :---: |
| **Iris (Approach 1, LabelPropagation)** | **US — Entropy / Margin / Least Confident** | — | **0.9231** |
| **Iris (Approach 1, LabelPropagation)** | **QBC — KL Divergence** | — | 0.8187 |
| **Iris (Approach 1, LabelPropagation)** | **QBC — Vote Entropy** | — | 0.7947 |
| **Wine (Approach 2, batch=10)** | **Entropy Sampling** | 0.3783 | **0.7291** |
| **Wine (Approach 2, batch=10)** | **Random Sampling** | 0.3549 | 0.7159 |
| **Wine (Approach 2, batch=10)** | **QBC — KL Divergence** | 0.2333 | 0.7082 |
| **Wine (Approach 2, batch=10)** | **Margin Sampling** | 0.3581 | 0.6857 |

### 3. Healthcare Stroke Dataset (Imbalanced, 16 Cycles)

| Query Strategy | Classifier | Testing Accuracy | Cycle 16 Pool F1 | Testing F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| **Entropy Uncertainty Sampling** | `ParzenWindowClassifier` | 94.29% | 0.0679 | **0.0455** |
| **Least Confidence Sampling** | `ParzenWindowClassifier` | 94.27% | 0.0675 | 0.0452 |
| **Random Sampling** | `ParzenWindowClassifier` | 94.16% | 0.0669 | 0.0444 |
| **Query-By-Committee** | `BaggingClassifier` | **94.54%** | 0.0525 | — |

> **Key Takeaway:** On severely imbalanced data like Stroke Prediction, accuracy rises to ~94.5% simply by favoring the majority class, while minority-class F1 remains low (~0.045–0.068) without class-rebalancing or imbalance-aware query strategies.

## Key Libraries

`scikit-activeml`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`
