"""Stage 2: sentence embeddings and the component classifier (clustering follows in Phase 6).

Run from the project root:  python pipelines/run_text.py
"""
import time

import pandas as pd

from recallradar.nlp.component_classifier import compare_models
from recallradar.nlp.embeddings import embed_complaints
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve
from recallradar.utils.tracking import log_run

log = get_logger("run_text")


def main() -> None:
    cfg, start = load_config(), time.time()
    complaints = pd.read_parquet(resolve(cfg["paths"]["interim"]) / "complaints.parquet")
    vectors = embed_complaints(complaints, cfg)
    log.info("Embeddings ready: %s", vectors.shape)
    results, predictions = compare_models(complaints, vectors, cfg)
    folder = resolve(cfg["paths"]["processed"])
    results.to_csv(folder / "classifier_results.csv", index=False)
    predictions.to_parquet(folder / "classifier_predictions.parquet", index=False)
    for r in results.to_dict("records"):
        log_run(cfg, "component_classifier", r.pop("model"), {"seed": cfg["seed"]}, r)
    log.info("Text stage finished in %.0f s", time.time() - start)


if __name__ == "__main__":
    main()
