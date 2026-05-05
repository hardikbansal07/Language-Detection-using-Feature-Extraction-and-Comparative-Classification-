"""
models.py — Classical classifiers and BERT-based pipeline.

Public API
----------
get_classical_classifiers()                     → dict[str, estimator]
train_classical_classifiers(X_tr, X_te, y_tr)  → dict[str, array]  {name: y_pred}
get_bert_embeddings(texts, ...)                 → np.ndarray  (n, hidden_size)
train_bert_classifier(X_tr, X_te, y_tr)         → np.ndarray  y_pred
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC


# ---------------------------------------------------------------------------
# Classical Classifiers
# ---------------------------------------------------------------------------

def get_classical_classifiers():
    """
    Return a dictionary of scikit-learn estimators.

    All classifiers are instantiated with fixed ``random_state`` values for
    reproducibility.  Parameters are intentionally kept simple so the
    comparison stays fair; tune them via ``config.py`` or CLI arguments if
    needed.

    Returns
    -------
    dict[str, estimator]
        Keys  : human-readable model names used in the comparison table.
        Values: unfitted scikit-learn estimator objects.

    Notes
    -----
    * ``LinearSVC`` is used instead of ``SVC(kernel='linear')`` because it
      is significantly faster on text feature matrices while producing
      equivalent accuracy.
    * ``ComplementNB`` is preferred over ``MultinomialNB`` for imbalanced
      corpora; both require non-negative inputs (guaranteed by TF-IDF + LBP).
    """
    return {
        "SVM (Linear)": LinearSVC(C=1.0, max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Naive Bayes": ComplementNB(alpha=0.1),
    }


def train_classical_classifiers(X_train, X_test, y_train, classifiers=None):
    """
    Fit every classifier on ``X_train`` and return predictions on ``X_test``.

    Parameters
    ----------
    X_train     : array-like or sparse matrix  (n_train, n_features)
    X_test      : array-like or sparse matrix  (n_test,  n_features)
    y_train     : array-like of shape (n_train,)
    classifiers : dict[str, estimator] | None
        If *None*, the default set from ``get_classical_classifiers()`` is used.

    Returns
    -------
    dict[str, np.ndarray]
        Maps each model name to its prediction array on the test set.
    """
    if classifiers is None:
        classifiers = get_classical_classifiers()

    predictions = {}
    for name, clf in classifiers.items():
        print(f"[models] Training {name} …", end=" ", flush=True)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        predictions[name] = y_pred
        print("done.")

    return predictions


# ---------------------------------------------------------------------------
# BERT Pipeline
# ---------------------------------------------------------------------------

def get_bert_embeddings(texts, model_name="bert-base-multilingual-cased",
                        max_length=128, batch_size=16, device=None):
    """
    Encode a list of texts into fixed-size embedding vectors using a
    pre-trained transformer model (pooler output).

    The model is loaded from HuggingFace Hub on first call; subsequent calls
    reuse the cached model if the same ``model_name`` is requested.

    Parameters
    ----------
    texts      : list[str]
    model_name : str   — any AutoModel-compatible HuggingFace checkpoint.
    max_length : int   — maximum token length (longer sequences are truncated).
    batch_size : int   — number of sentences processed at once (tune to VRAM).
    device     : torch.device | None
        If *None*, CUDA is used when available, otherwise CPU.

    Returns
    -------
    np.ndarray of shape (len(texts), hidden_size)
        For ``bert-base-multilingual-cased`` hidden_size = 768.

    Raises
    ------
    ImportError
        If ``torch`` or ``transformers`` are not installed.
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "The BERT pipeline requires 'torch' and 'transformers'.\n"
            "Install them with:  pip install torch transformers"
        ) from exc

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[models] Loading tokenizer & model: {model_name}  (device={device})")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    all_embeddings = []
    n = len(texts)
    for start in range(0, n, batch_size):
        batch = texts[start: start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)

        # pooler_output: (batch, hidden_size) — representation of [CLS] token
        embeddings = out.pooler_output.cpu().numpy()
        all_embeddings.append(embeddings)

        if (start // batch_size) % 5 == 0:
            done = min(start + batch_size, n)
            print(f"  [BERT] encoded {done}/{n} sentences …")

    return np.vstack(all_embeddings)


def train_bert_classifier(X_train_emb, X_test_emb, y_train):
    """
    Train a lightweight MLP classifier on top of pre-computed BERT embeddings.

    A two-layer MLP is chosen because it is expressive enough to learn
    language-specific patterns from the embedding space while remaining fast
    to train (no GPU required for this step).

    Parameters
    ----------
    X_train_emb : np.ndarray  (n_train, hidden_size)
    X_test_emb  : np.ndarray  (n_test,  hidden_size)
    y_train     : array-like  (n_train,)

    Returns
    -------
    np.ndarray  — predictions on ``X_test_emb``.
    """
    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
    )
    print("[models] Training MLP on BERT embeddings …", end=" ", flush=True)
    clf.fit(X_train_emb, y_train)
    print("done.")
    return clf.predict(X_test_emb)
