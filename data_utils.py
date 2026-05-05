"""
data_utils.py — Data loading, cleaning, and feature extraction.

Public API
----------
load_data(filepath, text_col, label_col) → (texts, labels)
clean_text(text)                         → str
get_tfidf_features(train, test, ...)     → (X_train, X_test, vectorizer)
get_lbp_features(texts, radius)          → np.ndarray  (n, 256)
get_combined_features(train, test, ...)  → (X_train, X_test)
"""

import os
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------------------------------------------------------
# Built-in sample sentences (used when no CSV file is provided)
# ---------------------------------------------------------------------------
_SAMPLE_DATA = [
    # ── English ──────────────────────────────────────────────────────────
    ("This is a simple English sentence.", "English"),
    ("How are you doing today?", "English"),
    ("The weather is really nice outside.", "English"),
    ("I love programming and machine learning.", "English"),
    ("Natural language processing is fascinating.", "English"),
    ("She went to the market to buy vegetables.", "English"),
    ("The cat sat on the mat near the window.", "English"),
    ("He is reading a book about artificial intelligence.", "English"),
    ("Technology has changed the way we communicate.", "English"),
    ("The train arrives at six o'clock every morning.", "English"),
    ("Children learn best through play and exploration.", "English"),
    ("We are planning a trip to the mountains next week.", "English"),
    ("The movie was absolutely brilliant and engaging.", "English"),
    ("Please submit your assignment before the deadline.", "English"),
    ("He solved the problem using a clever algorithm.", "English"),
    ("Democracy is the foundation of modern governance.", "English"),
    ("She plays the violin beautifully every evening.", "English"),
    ("The internet has transformed global communication.", "English"),
    ("We should protect the environment for future generations.", "English"),
    ("He ordered a cup of coffee and sat by the window.", "English"),

    # ── Hindi ─────────────────────────────────────────────────────────────
    ("यह एक हिंदी वाक्य है।", "Hindi"),
    ("आज मौसम बहुत अच्छा है।", "Hindi"),
    ("मुझे खाना बनाना पसंद है।", "Hindi"),
    ("भारत एक महान देश है।", "Hindi"),
    ("हिंदी भाषा बहुत सुंदर है।", "Hindi"),
    ("वह स्कूल जाती है।", "Hindi"),
    ("मेरा नाम हार्दिक है।", "Hindi"),
    ("कल बारिश होगी।", "Hindi"),
    ("यह किताब बहुत अच्छी है।", "Hindi"),
    ("हम सब मिलकर काम करेंगे।", "Hindi"),
    ("उसने परीक्षा में अच्छे अंक प्राप्त किए।", "Hindi"),
    ("बच्चे खेल के मैदान में खेल रहे हैं।", "Hindi"),
    ("आज का दिन बहुत खास है।", "Hindi"),
    ("वह रोज़ सुबह व्यायाम करती है।", "Hindi"),
    ("दिल्ली भारत की राजधानी है।", "Hindi"),
    ("उसने नई नौकरी प्राप्त की।", "Hindi"),
    ("हमें अपने बुजुर्गों का सम्मान करना चाहिए।", "Hindi"),
    ("रात को तारे बहुत सुंदर दिखते हैं।", "Hindi"),
    ("वह एक प्रसिद्ध लेखक हैं।", "Hindi"),
    ("पर्यावरण की रक्षा करना हमारी ज़िम्मेदारी है।", "Hindi"),

    # ── Hinglish (code-mixed Hindi + English) ────────────────────────────
    ("Yeh book bahut acchi hai!", "Hinglish"),
    ("Main aaj school gaya tha.", "Hinglish"),
    ("Kya tum kal party mein aaoge?", "Hinglish"),
    ("Mera favorite subject math hai.", "Hinglish"),
    ("Aaj bahut zyada kaam hai office mein.", "Hinglish"),
    ("Uski dress bahut beautiful thi.", "Hinglish"),
    ("Bhai, yeh movie must watch hai!", "Hinglish"),
    ("Mujhe coffee bahut pasand hai.", "Hinglish"),
    ("Aaj weather kaafi pleasant hai.", "Hinglish"),
    ("Hum log picnic pe gaye the.", "Hinglish"),
    ("Yaar, kal exam hai, padhai karo.", "Hinglish"),
    ("Mera phone charge nahi ho raha.", "Hinglish"),
    ("Is restaurant ka khana bahut tasty hai.", "Hinglish"),
    ("Woh bahut smart aur hardworking hai.", "Hinglish"),
    ("Train late ho gayi hai, wait karna padega.", "Hinglish"),
    ("Main kal doctor ke paas jaaunga.", "Hinglish"),
    ("Uska presentation really impressive tha.", "Hinglish"),
    ("Hum sab ne masti ki poori raat.", "Hinglish"),
    ("Project deadline kal hai, tension ho rahi hai.", "Hinglish"),
    ("Gym jaana chahta hoon lekin time nahi hai.", "Hinglish"),
]


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(filepath=None, text_col="text", label_col="label"):
    """
    Load text data from a CSV file, or fall back to built-in sample sentences.

    Parameters
    ----------
    filepath  : str | None
        Path to a CSV file.  The file must contain at least two columns
        whose names match `text_col` and `label_col`.
        If *None* or the path does not exist, the built-in sample data is used.
    text_col  : str  — name of the text column in the CSV.
    label_col : str  — name of the label column in the CSV.

    Returns
    -------
    texts  : list[str]
    labels : list[str]
    """
    if filepath and os.path.exists(filepath):
        df = pd.read_csv(filepath)
        if text_col not in df.columns or label_col not in df.columns:
            raise ValueError(
                f"CSV must contain columns '{text_col}' and '{label_col}'. "
                f"Found: {list(df.columns)}"
            )
        texts = df[text_col].astype(str).tolist()
        labels = df[label_col].astype(str).tolist()
        print(f"[data] Loaded {len(texts)} samples from '{filepath}'.")
    else:
        if filepath:
            print(f"[data] '{filepath}' not found — using built-in sample data.")
        else:
            print("[data] No filepath provided — using built-in sample data.")
        texts, labels = zip(*_SAMPLE_DATA)
        texts, labels = list(texts), list(labels)

    return texts, labels


# ---------------------------------------------------------------------------
# Text Cleaning
# ---------------------------------------------------------------------------

def clean_text(text):
    """
    Lightweight text normalisation that preserves Unicode (Devanagari, etc.).

    Steps
    -----
    1. Convert to string and strip leading/trailing whitespace.
    2. Collapse multiple whitespace characters into a single space.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------------------
# LBP-inspired Feature Extraction
# ---------------------------------------------------------------------------

def lbp_text_features(text, radius=2):
    """
    LBP-inspired (Local Binary Pattern) feature vector for a text string.

    Concept
    -------
    In image processing, LBP encodes a pixel by comparing it with its
    neighbours and recording a binary code (1 if neighbour > centre, else 0).
    Here the same idea is adapted for text:

    * Each character is mapped to its Unicode code-point value modulo 256
      (so the range stays within [0, 255]).
    * For each interior character (ignoring `radius` characters at both ends),
      the 2·radius neighbours are compared with the centre character.
    * The resulting binary pattern (an 8-bit or similar integer) is recorded.
    * A 256-bin normalised histogram of all patterns is returned as the
      feature vector.

    This captures local character-neighbourhood statistics that differ
    systematically between scripts (Devanagari vs Latin) and language styles.

    Parameters
    ----------
    text   : str
    radius : int — number of characters on each side to consider.

    Returns
    -------
    np.ndarray of shape (256,), dtype float64, sum ≈ 1.
    """
    if not text:
        return np.zeros(256, dtype=np.float64)

    codes = [ord(c) % 256 for c in text]
    n = len(codes)

    # Need at least one interior position
    if n < 2 * radius + 1:
        return np.zeros(256, dtype=np.float64)

    patterns = []
    window = 2 * radius   # number of neighbours (skip the centre)
    for i in range(radius, n - radius):
        pattern = 0
        for j in range(-radius, radius + 1):
            if j == 0:
                continue
            bit = 1 if codes[i + j] > codes[i] else 0
            pattern = (pattern << 1) | bit
        # Ensure pattern fits in 8 bits (handles radius > 4)
        patterns.append(pattern % 256)

    hist, _ = np.histogram(patterns, bins=256, range=(0, 256))
    total = hist.sum()
    if total > 0:
        hist = hist.astype(np.float64) / total
    return hist


def get_lbp_features(texts, radius=2):
    """
    Compute LBP-inspired feature matrix for a list of texts.

    Parameters
    ----------
    texts  : list[str]
    radius : int

    Returns
    -------
    np.ndarray of shape (len(texts), 256)
    """
    return np.array([lbp_text_features(t, radius) for t in texts],
                    dtype=np.float64)


# ---------------------------------------------------------------------------
# TF-IDF Feature Extraction
# ---------------------------------------------------------------------------

def get_tfidf_features(train_texts, test_texts,
                       max_features=10_000, ngram_range=(1, 3)):
    """
    Fit a character-level TF-IDF vectoriser on training data and transform
    both splits.

    Character-level n-grams are used because they capture script-specific
    patterns naturally (Devanagari vs Latin characters) and handle
    out-of-vocabulary Hinglish words better than word-level features.

    Parameters
    ----------
    train_texts   : list[str]
    test_texts    : list[str]
    max_features  : int   — vocabulary size cap.
    ngram_range   : tuple — (min_n, max_n) for character n-grams.

    Returns
    -------
    X_train    : scipy sparse matrix
    X_test     : scipy sparse matrix
    vectorizer : fitted TfidfVectorizer
    """
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",        # character n-grams within word boundaries
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,         # apply 1 + log(tf) scaling
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    print(f"[features] TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
    return X_train, X_test, vectorizer


# ---------------------------------------------------------------------------
# Combined Features (TF-IDF + LBP)
# ---------------------------------------------------------------------------

def get_combined_features(train_texts, test_texts,
                          tfidf_config=None,
                          use_lbp=True, lbp_radius=2):
    """
    Return a combined feature matrix of TF-IDF and (optionally) LBP features.

    Parameters
    ----------
    train_texts  : list[str]
    test_texts   : list[str]
    tfidf_config : dict | None — keyword arguments forwarded to
                   ``get_tfidf_features`` (e.g. max_features, ngram_range).
    use_lbp      : bool — whether to concatenate LBP features.
    lbp_radius   : int  — neighbourhood radius for LBP.

    Returns
    -------
    X_train : scipy sparse matrix  (n_train, n_features)
    X_test  : scipy sparse matrix  (n_test,  n_features)
    """
    cfg = tfidf_config or {}
    X_train_tfidf, X_test_tfidf, _ = get_tfidf_features(
        train_texts, test_texts, **cfg
    )

    if use_lbp:
        X_train_lbp = csr_matrix(get_lbp_features(train_texts, lbp_radius))
        X_test_lbp = csr_matrix(get_lbp_features(test_texts, lbp_radius))
        X_train = hstack([X_train_tfidf, X_train_lbp], format="csr")
        X_test = hstack([X_test_tfidf, X_test_lbp], format="csr")
        print(f"[features] Combined (TF-IDF + LBP) shape: "
              f"train={X_train.shape}, test={X_test.shape}")
    else:
        X_train, X_test = X_train_tfidf, X_test_tfidf
        print(f"[features] TF-IDF-only shape: "
              f"train={X_train.shape}, test={X_test.shape}")

    return X_train, X_test
