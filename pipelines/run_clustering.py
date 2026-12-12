"""Stage 2b: group complaints into issues and assign every complaint to one.

Run from the project root:  python pipelines/run_clustering.py            (embeddings, main method)
                            python pipelines/run_clustering.py --tfidf    (ablation)
"""
import argparse
import time

import numpy as np
import pandas as pd

from recallradar.clustering.assign_new import assign
from recallradar.clustering.label_clusters import build_catalogue
from recallradar.clustering.reduce_cluster import fit_issues, unit
from recallradar.nlp.embeddings import embed_complaints
from recallradar.nlp.issue_text import issue_texts
from recallradar.timeseries.build_series import usable
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve
from recallradar.utils.tracking import log_run

log = get_logger("run_clustering")


def tfidf_vectors(complaints: pd.DataFrame, cfg: dict) -> np.ndarray:
    """TF-IDF reduced to 384 dimensions, so that only the text representation differs."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts = issue_texts(complaints)
    dev = np.flatnonzero(complaints["received_date"] <= cfg["split"]["dev_end"])
    sample = np.random.default_rng(cfg["seed"]).permutation(dev)[:150_000]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=10, max_features=60_000,
                          sublinear_tf=True, dtype=np.float32).fit([texts[i] for i in sample])
    X = vec.transform(texts)
    svd = TruncatedSVD(384, random_state=cfg["seed"]).fit(X[np.sort(sample)])
    return np.vstack([unit(svd.transform(X[i:i + 50_000])).astype(np.float16) for i in range(0, X.shape[0], 50_000)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfidf", action="store_true")
    tfidf = ap.parse_args().tfidf
    cfg, start, folder = load_config(), time.time(), resolve(load_config()["paths"]["processed"])
    complaints = pd.read_parquet(resolve(cfg["paths"]["interim"]) / "complaints.parquet")
    vectors = tfidf_vectors(complaints, cfg) if tfidf else embed_complaints(complaints, cfg, "issue_embeddings", issue_texts)
    log.info("Vectors ready (%s): %s", "TF-IDF" if tfidf else "embeddings", vectors.shape)

    issues, centroids, members = fit_issues(complaints, vectors, cfg, "T" if tfidf else "I")
    keep = complaints.index.isin(usable(complaints).index)
    assigned = assign(complaints[keep], vectors[keep], issues, centroids, cfg["clustering"]["assign_min_similarity"])
    catalogue = build_catalogue(complaints, assigned, issues, members)
    share = (assigned["issue_id"] == "unassigned").mean()
    log.info("%d issues, %s complaints assigned, %.0f%% unassigned", len(issues), f"{(assigned['issue_id'] != 'unassigned').sum():,}", 100 * share)

    tag = "_tfidf" if tfidf else ""
    assigned.to_parquet(folder / f"complaint_issue{tag}.parquet", index=False)
    catalogue.to_parquet(folder / f"issues{tag}.parquet", index=False)
    np.save(folder / f"issue_centroids{tag}.npy", centroids)
    log_run(cfg, "clustering", "TF-IDF" if tfidf else "Embeddings", cfg["clustering"],
            {"issues": len(issues), "unassigned_share": share, "median_size": catalogue["size"].median()})
    log.info("Clustering finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
