"""Classical text models: keyword rules and TF-IDF with logistic regression."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from recallradar.nlp.keywords import keyword_hits


def keyword_predict(texts: pd.Series) -> np.ndarray:
    """The group with the most keyword matches; Other when nothing matches."""
    hits = keyword_hits(texts)
    return np.where(hits.max(axis=1) > 0, hits.idxmax(axis=1), "Other")


def tfidf_model(seed: int = 42) -> Pipeline:
    """Word (1-2) and character (3-5) n-grams, then logistic regression fitted by SGD."""
    common = {"sublinear_tf": True, "min_df": 5, "max_features": 150_000, "dtype": np.float32}
    return Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), **common)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common))])),
        ("logreg", SGDClassifier(loss="log_loss", alpha=2e-6, class_weight="balanced", max_iter=20,
                                 n_jobs=-1, random_state=seed))])
