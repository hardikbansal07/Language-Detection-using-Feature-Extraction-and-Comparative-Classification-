"""
evaluate.py — Metrics, confusion-matrix plots, and comparison tables.

Public API
----------
compute_metrics(y_true, y_pred, model_name) → dict
plot_confusion_matrix(y_true, y_pred, labels, model_name, save_dir)
print_comparison_table(all_results) → pd.DataFrame
save_results(all_results, save_dir)
"""

import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, model_name="Model"):
    """
    Compute accuracy, macro-F1, weighted-F1, and a full classification report.

    Parameters
    ----------
    y_true      : array-like — ground-truth labels.
    y_pred      : array-like — predicted labels.
    model_name  : str        — used for display only.

    Returns
    -------
    dict with keys:
        model, accuracy, f1_macro, f1_weighted,
        y_true, y_pred, report
    """
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, zero_division=0)

    print(f"\n{'=' * 55}")
    print(f"  Model        : {model_name}")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"  F1 (macro)   : {f1_macro:.4f}")
    print(f"  F1 (weighted): {f1_weighted:.4f}")
    print(f"\n  Classification Report:\n{report}")

    return {
        "model": model_name,
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "y_true": list(y_true),
        "y_pred": list(y_pred),
        "report": report,
    }


# ---------------------------------------------------------------------------
# Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, labels,
                          model_name="Model", save_dir="results"):
    """
    Plot and save a colour-coded confusion matrix as a PNG file.

    Requires matplotlib and seaborn.  If they are unavailable the function
    prints a warning and returns without raising an exception.

    Parameters
    ----------
    y_true     : array-like
    y_pred     : array-like
    labels     : list[str] — ordered list of class names.
    model_name : str       — title and used to build the output filename.
    save_dir   : str       — directory to write the PNG into.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend (works in headless env)
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[evaluate] matplotlib/seaborn not installed — skipping plots.")
        return

    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=12)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()

    safe_name = re.sub(r"[^\w\-]", "_", model_name)
    filepath = os.path.join(save_dir, f"{safe_name}_cm.png")
    fig.savefig(filepath, dpi=100)
    plt.close(fig)
    print(f"[evaluate] Confusion matrix saved → {filepath}")


# ---------------------------------------------------------------------------
# Comparison Table
# ---------------------------------------------------------------------------

def print_comparison_table(all_results):
    """
    Print a formatted summary table comparing all models.

    Parameters
    ----------
    all_results : dict[str, dict]
        Mapping of model name → metrics dict (as returned by compute_metrics).

    Returns
    -------
    pd.DataFrame sorted by Accuracy (descending).
    """
    rows = [
        {
            "Model": m["model"],
            "Accuracy": round(m["accuracy"], 4),
            "F1 (macro)": round(m["f1_macro"], 4),
            "F1 (weighted)": round(m["f1_weighted"], 4),
        }
        for m in all_results.values()
    ]
    df = (
        pd.DataFrame(rows)
        .sort_values("Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    print("\n" + "=" * 65)
    print("  MODEL COMPARISON TABLE")
    print("=" * 65)
    print(df.to_string(index=True))
    print("=" * 65)
    return df


# ---------------------------------------------------------------------------
# Persist Results
# ---------------------------------------------------------------------------

def save_results(all_results, save_dir="results"):
    """
    Save the comparison table to ``<save_dir>/model_comparison.csv``.

    Parameters
    ----------
    all_results : dict[str, dict]
    save_dir    : str

    Returns
    -------
    pd.DataFrame
    """
    os.makedirs(save_dir, exist_ok=True)

    rows = [
        {
            "Model": m["model"],
            "Accuracy": m["accuracy"],
            "F1_macro": m["f1_macro"],
            "F1_weighted": m["f1_weighted"],
        }
        for m in all_results.values()
    ]
    df = (
        pd.DataFrame(rows)
        .sort_values("Accuracy", ascending=False)
        .reset_index(drop=True)
    )

    csv_path = os.path.join(save_dir, "model_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"[evaluate] Results saved → {csv_path}")
    return df
