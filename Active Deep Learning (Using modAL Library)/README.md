# Active Deep Learning (Using modAL Library)

Deep Active Learning experiments built with **`modAL`** and **Keras (`scikeras`)**, evaluating multiple query strategies on balanced, imbalanced, and multi-class image recognition datasets.

## Problem Statement

Training deep neural networks from scratch or fine-tuning CNNs typically requires thousands of labeled images. This project investigates how pool-based active learning strategies can select the most valuable unlabeled images to annotate across iterative cycles—reducing annotation effort while tracking how different query strategies behave under both balanced and heavily imbalanced class distributions.

## Project Structure

```text
Active Deep Learning (Using modAL Library)/
├── README.md
├── Presentation.pdf
├── Technical Report.pdf
└── Code/
    ├── Active Learning Cycles Visualization.ipynb
    ├── MobileNet_Flowers Recognition.ipynb
    ├── MobileNet_Flowers Recognition (Imbalanced).ipynb
    └── ResNet50_CIFAR-10.ipynb
```

## Solution Overview

Each experiment wraps a pretrained ImageNet CNN (`MobileNet` or `ResNet50`) using `scikeras.wrappers.KerasClassifier` (or extracts deep features with PCA) and plugs it into `modAL.models.ActiveLearner`:

1. **Balanced Flowers Recognition (`MobileNet_Flowers Recognition.ipynb`):**
   - Loads 5 flower classes (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) resized to `224×224×3`, splits 50% train and 25%/25% validation/test, and starts with **682** initial labeled samples.
   - Compares a full-data non-active baseline against **10 cycles × 5 instances/cycle** using Entropy Sampling, Margin Sampling, Query-By-Committee (Vote Entropy), and Random Sampling.
2. **Imbalanced Flowers Recognition (`MobileNet_Flowers Recognition (Imbalanced).ipynb`):**
   - Artificially imbalances the Flowers dataset to **1,202** samples (**384** initial, **577** pool, **241** test—where Class 0 has 211 test samples vs. 4–10 samples for minority classes).
   - Runs **10 cycles × 40 instances/cycle** across Random, Entropy, Margin, Uncertainty, and Consensus Entropy sampling.
3. **CIFAR-10 Active Learning (`ResNet50_CIFAR-10.ipynb`):**
   - Builds a `ResNet50` (`32×32×3`, ImageNet weights, `include_top=False`) + 3×`Dense(100, relu)` + `Dense(10, softmax)` classifier.
   - Starts with **5,000** labeled samples and runs **15 cycles × 2,500 instances/cycle**, evaluated on all **10,000** CIFAR-10 test images.
4. **2D Cycle Visualization (`Active Learning Cycles Visualization.ipynb`):**
   - Extracts `MobileNet` features, projects them to 2D with `PCA(n_components=2)`, and trains an `SVC(kernel='rbf', probability=True)` with `entropy_sampling` over **10 cycles** (comparing **5 instances/cycle** with 682 initial samples vs. **150 instances/cycle** with 658 initial samples) to plot queried points in feature space.

## Results & Metrics

### 1. MobileNet on Flowers Recognition (Balanced)
- **Baseline (Full Training Set, Without Active Learning):** Weighted Test F1 = **0.9074**

| Query Strategy | Final Validation Micro-F1 (Cycle 10) | Test Weighted F1 |
| :--- | :---: | :---: |
| **Margin Sampling** | 0.8806 | **0.88** |
| **Random Sampling** | 0.8852 | **0.88** |
| **Entropy Sampling** | 0.8818 | 0.87 |
| **Query-By-Committee (Vote Entropy)** | 0.8741 | 0.87 |

### 2. MobileNet on Flowers Recognition (Imbalanced) — Iteration 10 Test Metrics

| Query Strategy | Test F1-Score | Test Accuracy |
| :--- | :---: | :---: |
| **Entropy Sampling** | **0.8241** | **87.55%** |
| **Uncertainty Sampling** | 0.8227 | 86.31% |
| **Margin Sampling** | 0.8174 | **87.55%** |
| **Random Sampling** | 0.8174 | **87.55%** |
| **Consensus Entropy Sampling** | 0.8091 | 85.89% |

### 3. ResNet50 on CIFAR-10 — Iteration 15 Test Metrics

| Query Strategy | Test F1-Score | Test Accuracy |
| :--- | :---: | :---: |
| **Consensus Entropy Sampling** | **0.5494** | 54.54% |
| **Entropy Sampling** | 0.5478 | **55.12%** |
| **Margin Sampling** | 0.5384 | 54.68% |
| **Random Sampling** | 0.5374 | 54.25% |
| **Uncertainty Sampling** | 0.5249 | 53.34% |

### 4. Active Learning Cycles Visualization (MobileNet + PCA + RBF SVC)
- **Run 1 (682 initial, 10 cycles × 5 instances):** Initial Accuracy `0.5674`, Cycle 10 Validation Micro-F1 `0.5795` (Test Accuracy `0.2009`, Test F1 `0.2032` — note that `pca.fit_transform` is called separately on `X_test_features`, shifting the test projection).
- **Run 2 (658 initial, 10 cycles × 150 instances):** Initial Accuracy `0.5729`, Cycle 10 Validation Micro-F1 `0.5724` (Test Accuracy `0.1843`, Test F1 `0.1776`).

## Key Libraries

`modAL`, `scikeras`, `tensorflow` / `keras`, `scikit-learn`, `numpy`, `opencv-python`, `matplotlib`, `seaborn`, `joblib`
