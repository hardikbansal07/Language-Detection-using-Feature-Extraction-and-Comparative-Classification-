"""
config.py — Central configuration for the Language Detection Pipeline.

Edit these values to tune the pipeline without touching core logic.
"""

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# Path to a CSV file that must contain at least two columns:
#   TEXT_COLUMN  →  raw text (Hindi / English / Hinglish)
#   LABEL_COLUMN →  class label (e.g. "Hindi", "English", "Hinglish")
# If the file is missing, built-in sample sentences are used automatically.
DATA_PATH = "data/language_data.csv"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"

# Fraction of data reserved for testing (same split used by ALL models)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------
TFIDF_MAX_FEATURES = 10_000   # vocabulary cap
TFIDF_NGRAM_RANGE = (1, 3)    # character n-gram range (works well for multilingual)

# ---------------------------------------------------------------------------
# LBP-inspired text features
# ---------------------------------------------------------------------------
# Neighbourhood radius: how many characters on each side are compared
LBP_RADIUS = 2

# ---------------------------------------------------------------------------
# BERT
# ---------------------------------------------------------------------------
# Any HuggingFace AutoModel-compatible name works here, e.g.:
#   "bert-base-multilingual-cased"   ← default, good for Hindi/English/Hinglish
#   "ai4bharat/indic-bert"           ← IndicBERT, optimised for Indian languages
BERT_MODEL_NAME = "bert-base-multilingual-cased"
BERT_MAX_LENGTH = 128    # tokens per sentence (longer sequences are truncated)
BERT_BATCH_SIZE = 16     # inference batch size (reduce if you run out of RAM/VRAM)

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
RESULTS_PATH = "results"   # directory where CSVs and confusion-matrix PNGs are saved
