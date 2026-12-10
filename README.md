# Active Learning

A collection of pool-based **Active Learning** experiments across both **Deep Learning** (using `modAL` + `scikeras`/Keras) and **Classical Machine Learning** (using `scikit-activeml` + `scikit-learn`).

## Problem Statement

Labeling large datasets for supervised learning is often expensive, slow, or requires domain experts (e.g., medical diagnosis or large-scale image annotation). Pool-based active learning solves this by starting with a small labeled seed set and iteratively querying an oracle to label only the **most informative samples** from an unlabeled pool—achieving strong generalization with substantially fewer labeled examples.

## Project Structure

```text
Active Learning/
├── README.md
├── Active Deep Learning (Using modAL Library)/
│   ├── README.md
│   ├── Presentation.pdf
│   ├── Technical Report.pdf
│   └── Code/
│       ├── Active Learning Cycles Visualization.ipynb
│       ├── MobileNet_Flowers Recognition (Imbalanced).ipynb
│       ├── MobileNet_Flowers Recognition.ipynb
│       └── ResNet50_CIFAR-10.ipynb
└── Active Machine Learning (Using scikit-activeml Library)/
    ├── README.md
    ├── Presentation.pdf
    ├── Technical Report.pdf
    └── Code/
        ├── Breast Cancer.ipynb
        ├── Health Care Stroke (Imbalanced).ipynb
        └── Wine & IRIS.ipynb
```

## Sub-Projects

| Sub-Project | Framework & Models | Datasets | Best Reported Result | Details |
| :--- | :--- | :--- | :--- | :--- |
| **[Active Deep Learning (Using modAL Library)](./Active%20Deep%20Learning%20%28Using%20modAL%20Library%29/README.md)** | `modAL`, `scikeras`, Keras (`MobileNet`, `ResNet50`), `SVC` + `PCA` | Flowers (5 classes, balanced & imbalanced), CIFAR-10 | **0.88** Test F1 on Flowers; **87.55%** Acc (**0.8241** F1) on Imbalanced Flowers; **55.12%** Acc on CIFAR-10 | [Read more](./Active%20Deep%20Learning%20%28Using%20modAL%20Library%29/README.md) |
| **[Active Machine Learning (Using scikit-activeml Library)](./Active%20Machine%20Learning%20%28Using%20scikit-activeml%20Library%29/README.md)** | `scikit-activeml`, `SVC`, `LabelPropagation`, `ParzenWindowClassifier`, `BaggingClassifier` | Breast Cancer, Iris, Wine, Healthcare Stroke (imbalanced) | **0.9297** Test F1 on Breast Cancer; **0.9231** Test F1 on Iris; **0.7291** Test F1 on Wine | [Read more](./Active%20Machine%20Learning%20%28Using%20scikit-activeml%20Library%29/README.md) |

## How the Solution Works

1. **Seed & Pool Split:** Datasets are split into a small initial labeled training set, a large unlabeled pool, and a held-out test (and/or validation) set.
2. **Query Strategy Comparison:** Across iterative active learning cycles, models select batches of informative samples using **Uncertainty Sampling** (Entropy, Margin, Least Confident), **Query-By-Committee (QBC)** (Vote Entropy, KL Divergence, Consensus Entropy), and **Random Sampling** as a baseline.
3. **Evaluation & Visualization:** Performance (F1-score and Accuracy) is tracked across every cycle, alongside confusion matrices, multi-strategy learning curves, and 2D PCA query visualizations—including stress tests on **imbalanced datasets**.

## Key Libraries

- `modAL`, `scikeras`, `tensorflow` / `keras`
- `scikit-activeml`, `scikit-learn`
- `numpy`, `pandas`, `matplotlib`, `seaborn`
