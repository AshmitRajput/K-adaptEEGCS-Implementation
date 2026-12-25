# 🧠 k-AdaptEEGCS: EEG Channel Selection for Motor Imagery

![Python](https://img.shields.io/badge/Python-3-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Platform](https://img.shields.io/badge/Google-Colab-yellow) ![Accuracy](https://img.shields.io/badge/Test%20accuracy-63.01%25-green)

> Can a computer read *imagined* movement from fewer EEG electrodes? This project implements the k-AdaptEEGCS idea and explores it as a step towards a brain-controlled wheelchair.

**Minor project, B.Tech IT, IIIT Bhopal**
By **Ashmit Rajput**, supervised by **Dr. Nikhil Kumar Singh**

Major Project (**Transfer Learning & Few shot fine tuning**) - https://github.com/AshmitRajput/Personalized-EEG-Motor-Imagery-Classification
## 📌 Introduction

A **Brain-Computer Interface (BCI)** turns brain activity into commands for a device, without needing muscle movement. We record that activity with **EEG** (electroencephalography), using electrodes on the scalp. In **motor imagery**, a person only *imagines* a movement, and the model guesses which one.

EEG is noisy, differs between people and often has redundant channels. **k-AdaptEEGCS** (adaptive-threshold EEG channel selection) keeps only the most representative channels, chosen with K-Means clustering and a data-driven threshold.

![EEG wheelchair framework](visuals/wheelchair-framework.png)

*Conceptual application. Figure source: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0169260718304620). The wheelchair was not built or tested in this project.*

## 🗂️ Dataset

[BCI Competition IV, Dataset 2a](https://www.kaggle.com/datasets/reader443/bci-competition-iv-dataset-2a-in-mat-format)

| Property | Value |
|---|---|
| Subjects | 9 (training sessions only) |
| Trials | 2,592 (288 per subject) |
| EEG channels | 22, at 250 Hz |
| Window | 1,000 samples (4 s from trial start) |
| Classes | Left hand, right hand, feet, tongue |
| Split | 80% train (2,073), 20% test (519), stratified |

A possible wheelchair mapping is left hand → Left, right hand → Right, feet → Forward, tongue → Stop.

## 🧩 Ways to Approach the Problem

### K-Means + adaptive threshold (k-AdaptEEGCS)

1. Treat each channel's signal as one data point.
2. Group the channels into `k = 2` clusters.
3. Measure each channel's Euclidean distance to its cluster centroid.
4. Set `threshold = μ + l·σ` of those distances (`l = 0.5`).
5. Keep the channels with `distance ≤ threshold`.

**Result: 22 → 14 channels (36.36% reduction).**

### Common Spatial Pattern (CSP)

CSP learns weighted combinations of channels whose signal power differs strongly between classes. The log-variance of these filtered signals is then used as features. It is designed for two classes, so four-class problems use strategies such as one-vs-rest.

CSP *combines* channels, while k-AdaptEEGCS *selects* them.

### Deep learning (CNN and EEGNet)

A generic CNN treats EEG like an image. **EEGNet** is a compact network designed for EEG: it learns time filters first, then spatial filters across channels.

## 🔬 What We Did

```mermaid
flowchart LR
    A[22-channel EEG] --> B[Standardize] --> C[K-Means channel selection] --> D[14 channels] --> E[CNN / EEGNet] --> F[4 classes]
```

### Approach 1: Baseline 2D CNN (28.71%)

Three convolution blocks on the 14 selected channels. Training accuracy climbed to about 60%, but validation stayed mostly between 23% and 40%: clear **overfitting**, close to the 25% chance level on the test set.

![Baseline CNN results](visuals/baseline-cnn-results.png)

### Approach 2: EEGNet-inspired model (63.01%)

We added per-channel standardization, temporal, depthwise and separable convolutions, dropout, early stopping and learning-rate reduction.

![EEGNet training curves](visuals/eegnet-training-curves.png)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| 0: Left hand | 0.61 | 0.68 | 0.64 |
| 1: Right hand | 0.62 | 0.67 | 0.64 |
| 2: Feet | 0.63 | 0.55 | 0.59 |
| 3: Tongue | 0.66 | 0.62 | 0.64 |

The training loop used in this approach is shown below.

![Training workflow](visuals/training-workflow.png)

### Other experiments from our project report

| Model | Reported accuracy | In this notebook? |
|---|---|---|
| Random Forest | 28% | No |
| XGBoost | 32% | No |
| CNN | 30% | Yes (28.71% in saved run) |
| EEGNet | 63% | Yes (63.01%) |
| CSP + EEGNet | 64.13–64.16% | No |

![Report results](visuals/report-final-results.png)

*Optimized run as shown in the project report (64.16%).*

## 📉 Why Is Our Score Lower Than the Paper's?

The [k-AdaptEEGCS paper](https://ieeexplore.ieee.org/author/37089238874) (Abdullah et al., *IEEE Sensors Letters*, 2024) reports **93.09% average accuracy** with **67% channel reduction** on BCI competition datasets. We reached **63.01%** with 36% reduction.

The two numbers are not a like-for-like comparison, as our setup may differ from theirs. Likely reasons for the gap:

- **Small dataset.** Deep networks usually need far more than our 2,073 training trials.
- **Mixed subjects.** We pooled all 9 people, and brain patterns vary a lot between individuals.
- **Time window.** We used 0–4 s from trial start. In Dataset 2a the cue appears at 2 s and imagery lasts until 6 s, so we likely missed half of it.
- **No band-pass filter** in the notebook (8–30 Hz is common for motor imagery).
- **Four classes**, which is harder than a two-class task.

We have not run experiments to measure how much each factor contributes.

## 🚀 How to Run

1. Open `k_adapt_eegcs.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Run all cells. The dataset downloads through `kagglehub`.

Results can vary slightly between runs.

## 🔭 Future Work

- Use the 2–6 s window and add band-pass filtering.
- Train and evaluate per subject, and test on the separate evaluation sessions.
- Compare all 22 channels against the selected 14.
- Add CSP to the notebook and tune `k` and `l`.
- Explore transfer learning and real-time headsets.
