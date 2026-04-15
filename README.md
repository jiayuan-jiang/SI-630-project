# Detecting City-Level Power Outage Events from Social Media using NLP

SI630 Winter 2026 — Jiayuan Jiang

## Overview

This project investigates whether social media text can be used to detect power outage events at the city level. A DeBERTa-v3-base classifier is fine-tuned to distinguish outage-related tweets from unrelated posts, then evaluated on both an in-domain test set and an out-of-distribution cross-domain dataset from Washington State.

## Repository Structure

```
.
├── train_final.py        # DeBERTa-v3-base fine-tuning with FGM adversarial training
├── train_baselines.py    # TF-IDF baselines (LR, SVM, GBM)
├── requirements.txt      # Python dependencies
├── data/
│   ├── data.csv          # Primary dataset (northeastern US, ~38k tweets)
│   └── wa_tweets.csv     # Cross-domain dataset (Washington State, ~6k tweets)
└── reports/
    ├── summary.json      # Full numeric results
    ├── training_curves.png
    ├── cm_data.png / cm_wa.png
    ├── roc_pr_data.png / roc_pr_wa.png
    └── threshold_sweep_data.png / threshold_sweep_wa.png
```

## Results

| Model | Macro F1 | Outage F1 | ROC-AUC |
|-------|----------|-----------|---------|
| GBM (TF-IDF) | 0.693 | 0.679 | 0.759 |
| SVM (TF-IDF) | 0.709 | 0.714 | 0.787 |
| LR  (TF-IDF) | 0.713 | 0.713 | 0.786 |
| **DeBERTa-v3-base** | **0.758** | **0.745** | **0.825** |

Cross-domain evaluation on the Washington State dataset (3.8% outage rate) shows outage F1 drops to 0.248 at the default threshold, highlighting the challenge of real-world deployment under class imbalance.

## Setup

```bash
pip install -r requirements.txt
python train_baselines.py   # TF-IDF baselines (~1 min, CPU)
python train_final.py       # DeBERTa fine-tuning (~45 min, GPU recommended)
```
