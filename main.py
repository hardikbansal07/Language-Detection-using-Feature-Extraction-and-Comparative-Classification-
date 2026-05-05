"""
main.py — Entry point for the Cross-Cultural Language Detection Pipeline.

Pipeline steps
--------------
1. Load data  (CSV or built-in sample sentences)
2. Train / test split  (same split for ALL models)
3. Feature extraction  (TF-IDF + optional LBP-inspired features)
4. Classical classifiers  (SVM, Random Forest, Logistic Regression, Naive Bayes)
5. BERT pipeline  (optional — embeddings + MLP classifier)
6. Compare results and save (table to stdout + CSV; confusion-matrix PNGs)

Usage
-----
# Run classical models only (default):
    python main.py

# Run with your own CSV:
    python main.py --data path/to/data.csv

# Also run BERT pipeline:
    python main.py --bert

# Use IndicBERT instead of mBERT:
    python main.py --bert --bert_model ai4bharat/indic-bert

# Skip LBP features (TF-IDF only):
    python main.py --no_lbp

# Full help:
    python main.py --help
"""

import argparse
import sys

from sklearn.model_selection import train_test_split

from config import (
    BERT_BATCH_SIZE,
    BERT_MAX_LENGTH,
    BERT_MODEL_NAME,
    DATA_PATH,
    LABEL_COLUMN,
    LBP_RADIUS,
    RANDOM_STATE,
    RESULTS_PATH,
    TEST_SIZE,
    TEXT_COLUMN,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
)
from data_utils import clean_text, get_combined_features, load_data
from evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    print_comparison_table,
    save_results,
)
from models import (
    get_bert_embeddings,
    get_classical_classifiers,
    train_bert_classifier,
    train_classical_classifiers,
)


# ---------------------------------------------------------------------------
# Argument Parsing
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Cross-Cultural Language Detection Pipeline "
                    "(Hindi / English / Hinglish)"
    )
    parser.add_argument(
        "--data", type=str, default=DATA_PATH,
        help=f"Path to CSV data file (default: {DATA_PATH}). "
             "Must contain columns specified by --text_col and --label_col."
    )
    parser.add_argument(
        "--text_col", type=str, default=TEXT_COLUMN,
        help=f"Name of the text column in the CSV (default: '{TEXT_COLUMN}')."
    )
    parser.add_argument(
        "--label_col", type=str, default=LABEL_COLUMN,
        help=f"Name of the label column in the CSV (default: '{LABEL_COLUMN}')."
    )
    parser.add_argument(
        "--bert", action="store_true",
        help="Run the BERT pipeline in addition to classical classifiers. "
             "Requires 'torch' and 'transformers' to be installed."
    )
    parser.add_argument(
        "--bert_model", type=str, default=BERT_MODEL_NAME,
        help=f"HuggingFace model name for BERT (default: '{BERT_MODEL_NAME}'). "
             "Example: 'ai4bharat/indic-bert'."
    )
    parser.add_argument(
        "--no_lbp", action="store_true",
        help="Disable LBP-inspired feature extraction (use TF-IDF only)."
    )
    parser.add_argument(
        "--results_dir", type=str, default=RESULTS_PATH,
        help=f"Directory to save results and plots (default: '{RESULTS_PATH}')."
    )
    parser.add_argument(
        "--skip_plots", action="store_true",
        help="Skip saving confusion-matrix PNG files."
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args=None):
    """
    Execute the full language-detection pipeline.

    Parameters
    ----------
    args : argparse.Namespace | None
        Parsed CLI arguments.  If *None*, ``parse_args()`` is called
        automatically (normal CLI usage).

    Returns
    -------
    dict[str, dict]
        Mapping of model name → metrics dict (from ``compute_metrics``).
    """
    if args is None:
        args = parse_args()

    # -----------------------------------------------------------------------
    # Step 1 — Load Data
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 1 — LOAD DATA")
    print("=" * 60)
    texts, labels = load_data(args.data, args.text_col, args.label_col)
    texts = [clean_text(t) for t in texts]

    class_labels = sorted(set(labels))
    print(f"[main] Classes        : {class_labels}")
    print(f"[main] Total samples  : {len(texts)}")

    # -----------------------------------------------------------------------
    # Step 2 — Train / Test Split
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 2 — TRAIN / TEST SPLIT")
    print("=" * 60)

    # Use stratified split when possible; fall back gracefully for tiny datasets
    try:
        train_texts, test_texts, y_train, y_test = train_test_split(
            texts, labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
    except ValueError:
        print("[main] Warning: dataset too small for stratified split — "
              "falling back to random split.")
        train_texts, test_texts, y_train, y_test = train_test_split(
            texts, labels,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )

    print(f"[main] Train: {len(train_texts)}   Test: {len(test_texts)}")

    # -----------------------------------------------------------------------
    # Step 3 — Feature Extraction
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 3 — FEATURE EXTRACTION  (TF-IDF"
          + (" + LBP)" if not args.no_lbp else " only)"))
    print("=" * 60)

    X_train, X_test = get_combined_features(
        train_texts, test_texts,
        tfidf_config={
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": TFIDF_NGRAM_RANGE,
        },
        use_lbp=not args.no_lbp,
        lbp_radius=LBP_RADIUS,
    )

    # -----------------------------------------------------------------------
    # Step 4 — Classical Classifiers
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 4 — CLASSICAL CLASSIFIERS")
    print("=" * 60)

    classifiers = get_classical_classifiers()
    classical_preds = train_classical_classifiers(X_train, X_test, y_train, classifiers)

    all_results = {}
    for model_name, y_pred in classical_preds.items():
        metrics = compute_metrics(y_test, y_pred, model_name)
        all_results[model_name] = metrics

    # -----------------------------------------------------------------------
    # Step 5 — BERT Pipeline (optional)
    # -----------------------------------------------------------------------
    if args.bert:
        print("\n" + "=" * 60)
        print("  STEP 5 — BERT PIPELINE")
        print("=" * 60)

        print("[main] Extracting BERT embeddings for training set …")
        X_train_bert = get_bert_embeddings(
            train_texts,
            model_name=args.bert_model,
            max_length=BERT_MAX_LENGTH,
            batch_size=BERT_BATCH_SIZE,
        )
        print("[main] Extracting BERT embeddings for test set …")
        X_test_bert = get_bert_embeddings(
            test_texts,
            model_name=args.bert_model,
            max_length=BERT_MAX_LENGTH,
            batch_size=BERT_BATCH_SIZE,
        )

        y_pred_bert = train_bert_classifier(X_train_bert, X_test_bert, y_train)

        bert_label = f"BERT ({args.bert_model.split('/')[-1]}) + MLP"
        bert_metrics = compute_metrics(y_test, y_pred_bert, bert_label)
        all_results[bert_label] = bert_metrics
    else:
        print("\n[main] BERT pipeline skipped (pass --bert to enable).")

    # -----------------------------------------------------------------------
    # Step 6 — Compare and Save Results
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 6 — RESULTS SUMMARY")
    print("=" * 60)

    print_comparison_table(all_results)
    save_results(all_results, args.results_dir)

    if not args.skip_plots:
        for metrics in all_results.values():
            plot_confusion_matrix(
                metrics["y_true"],
                metrics["y_pred"],
                class_labels,
                model_name=metrics["model"],
                save_dir=args.results_dir,
            )

    print("\n[main] Pipeline complete!  Results saved to:", args.results_dir)
    return all_results


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_pipeline()
