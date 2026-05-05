# Cross-Cultural Language Detection
### Feature Extraction & Comparative Classification (Hindi · English · Hinglish)

A **modular, research-oriented pipeline** that compares classical machine-learning classifiers and a BERT-based deep-learning approach for detecting the language of short text snippets — with a focus on code-mixed Hinglish data.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [Setup & Installation](#setup--installation)
4. [Quick Start](#quick-start)
5. [Usage & CLI Options](#usage--cli-options)
6. [Adding Your Own Data](#adding-your-own-data)
7. [Switching BERT Models](#switching-bert-models)
8. [Output & Results](#output--results)
9. [Pipeline Details](#pipeline-details)
10. [References](#references)

---

## Project Overview

This project implements a **comparative language-detection pipeline** across three language classes:

| Class      | Example                                          |
|------------|--------------------------------------------------|
| English    | *"Natural language processing is fascinating."* |
| Hindi      | *"यह किताब बहुत अच्छी है।"*                    |
| Hinglish   | *"Bhai, yeh movie must watch hai!"*             |

**Key features:**

- Built-in sample sentences (Hindi, English, Hinglish) — runs out of the box with no data file.
- Character-level **TF-IDF** features (effective for multilingual/code-mixed text).
- **LBP-inspired** (Local Binary Pattern) textual feature extraction — captures local character neighbourhood statistics that differ systematically between scripts.
- Classical classifiers via **scikit-learn**: SVM, Random Forest, Logistic Regression, Naive Bayes — all evaluated on the **same train/test split**.
- Optional **BERT pipeline** using HuggingFace Transformers (`bert-base-multilingual-cased` or `IndicBERT`): extract sentence embeddings, then train a lightweight MLP classifier.
- Automatic **comparison table** (accuracy, F1 macro/weighted) printed to stdout and saved to CSV.
- **Confusion-matrix PNG** saved for every model.

---

## Project Structure

```
.
├── main.py           # Pipeline entry point — orchestrates all steps
├── config.py         # Central configuration (model hyperparams, paths, …)
├── data_utils.py     # Data loading, text cleaning, TF-IDF, LBP features
├── models.py         # Classical classifiers and BERT embedding + MLP
├── evaluate.py       # Metrics, confusion-matrix plots, comparison table
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── results/          # Created automatically — CSVs and PNG plots saved here
```

---

## Setup & Installation

### Prerequisites

- Python 3.8 or newer
- pip

### Install dependencies

```bash
# Clone the repository
git clone https://github.com/hardikbansal07/Language-Detection-using-Feature-Extraction-and-Comparative-Classification-.git
cd Language-Detection-using-Feature-Extraction-and-Comparative-Classification-

# (Recommended) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt
```

> **BERT pipeline only** — `torch` and `transformers` are listed in `requirements.txt`.
> If you only want to run classical classifiers you can skip those two packages:
> ```bash
> pip install scikit-learn numpy pandas scipy matplotlib seaborn
> ```

---

## Quick Start

```bash
# Run with built-in sample sentences (no data file needed)
python main.py
```

This will:

1. Load 60 built-in sentences (20 per class).
2. Extract TF-IDF + LBP features.
3. Train and evaluate SVM, Random Forest, Logistic Regression, Naive Bayes.
4. Print a comparison table.
5. Save results to `results/model_comparison.csv` and confusion-matrix PNGs.

---

## Usage & CLI Options

```
python main.py [options]
```

| Option | Default | Description |
|---|---|---|
| `--data PATH` | `data/language_data.csv` | Path to your CSV file. Falls back to built-in samples if not found. |
| `--text_col NAME` | `text` | Column name for the input text. |
| `--label_col NAME` | `label` | Column name for the language label. |
| `--bert` | *(off)* | Enable the BERT pipeline (requires `torch` + `transformers`). |
| `--bert_model NAME` | `bert-base-multilingual-cased` | HuggingFace model ID. |
| `--no_lbp` | *(off)* | Use TF-IDF features only (skip LBP). |
| `--results_dir DIR` | `results` | Directory to save the CSV and PNG files. |
| `--skip_plots` | *(off)* | Skip saving confusion-matrix PNG files. |

### Examples

```bash
# Classical models with your own data
python main.py --data data/my_dataset.csv

# Add BERT pipeline (uses bert-base-multilingual-cased by default)
python main.py --bert

# Switch to IndicBERT
python main.py --bert --bert_model ai4bharat/indic-bert

# TF-IDF only (no LBP features)
python main.py --no_lbp

# Save results in a custom folder, skip plots
python main.py --results_dir output/run1 --skip_plots
```

---

## Adding Your Own Data

1. Prepare a **CSV file** with at least two columns:

   | text | label |
   |------|-------|
   | This is English. | English |
   | यह हिंदी है। | Hindi |
   | Yeh Hinglish hai! | Hinglish |

2. Pass the file path with `--data`:

   ```bash
   python main.py --data path/to/your_data.csv
   ```

3. If your columns have different names, specify them:

   ```bash
   python main.py --data path/to/your_data.csv --text_col sentence --label_col language
   ```

> **Tip:** The more balanced your dataset is (equal samples per class), the more reliable the evaluation metrics.

---

## Switching BERT Models

Any HuggingFace **AutoModel**-compatible checkpoint can be used.  The model is downloaded from the HuggingFace Hub on first use and cached locally.

| Model | Flag | Best for |
|---|---|---|
| `bert-base-multilingual-cased` | *(default)* | General multilingual text |
| `ai4bharat/indic-bert` | `--bert_model ai4bharat/indic-bert` | Indian languages (Hindi, etc.) |
| `xlm-roberta-base` | `--bert_model xlm-roberta-base` | Strong cross-lingual baseline |

```bash
# Example: use XLM-RoBERTa
python main.py --bert --bert_model xlm-roberta-base
```

To change the default permanently, edit `BERT_MODEL_NAME` in `config.py`.

---

## Output & Results

After running the pipeline, the `results/` directory contains:

```
results/
├── model_comparison.csv           # Accuracy and F1 scores for all models
├── SVM__Linear__cm.png            # Confusion matrix — SVM
├── Random_Forest_cm.png           # Confusion matrix — Random Forest
├── Logistic_Regression_cm.png     # Confusion matrix — Logistic Regression
├── Naive_Bayes_cm.png             # Confusion matrix — Naive Bayes
└── BERT_bert-base-multilingual-cased__MLP_cm.png   # (if --bert was used)
```

Example comparison table printed to stdout:

```
=================================================================
  MODEL COMPARISON TABLE
=================================================================
               Model  Accuracy  F1 (macro)  F1 (weighted)
 Logistic Regression    0.9167      0.9167         0.9167
         SVM (Linear)   0.9167      0.9167         0.9167
       Random Forest     0.8333      0.8333         0.8333
         Naive Bayes     0.8333      0.8333         0.8333
=================================================================
```

---

## Pipeline Details

### Feature Extraction

| Method | Description |
|--------|-------------|
| **TF-IDF** (character n-grams) | `char_wb` analyser with n-grams 1–3. Captures script-level patterns (Devanagari vs Latin) and handles out-of-vocabulary Hinglish words. |
| **LBP-inspired features** | Each character's Unicode code-point is compared to its neighbours (radius = 2). The resulting binary patterns form a 256-bin normalised histogram. This captures local character-neighbourhood statistics that differ between language families. |

### Classical Classifiers

| Classifier | Implementation | Notes |
|------------|----------------|-------|
| SVM | `LinearSVC` (scikit-learn) | Fast linear SVM; well-suited for high-dimensional sparse text features. |
| Random Forest | `RandomForestClassifier` | 100 trees; captures non-linear feature interactions. |
| Logistic Regression | `LogisticRegression` | Strong baseline with L2 regularisation. |
| Naive Bayes | `ComplementNB` | Robust for imbalanced classes; requires non-negative features (guaranteed by TF-IDF + LBP). |

### BERT Pipeline

1. **Embedding extraction** — the pre-trained transformer model encodes each sentence into a 768-dimensional vector (pooler output of the `[CLS]` token).  No fine-tuning is performed; this is a *feature extraction* approach.
2. **MLP classifier** — a two-hidden-layer MLP (`256 → 128 → n_classes`) is trained on the extracted embeddings using the same train/test split.
3. **Evaluation** — same metrics (accuracy, F1 macro/weighted, confusion matrix) as classical models for a fair comparison.

---

## References

- Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* arXiv:1810.04805
- Khanuja et al. (2021). *MuRIL: Multilingual Representations for Indian Languages.* arXiv:2103.10730
- AI4Bharat. *IndicBERT* — <https://huggingface.co/ai4bharat/indic-bert>
- Ojha et al. (2020). *Automatic Identification of Hindi-English Code-Mixed Social Media Text.* arXiv:2105.04387
- Ojha & Zampieri (2020). *LID at Large: Language Identification on Code-Mixed Hindi-English Social Media Text.* ACL Anthology W18-3208.
- Huang et al. (2016). *Text Classification Using LBP-based Feature Extraction.* IEEE.
