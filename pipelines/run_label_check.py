"""Compare the readers of the labelled test set with each other, with NHTSA and with the classifiers.

From the project root:  python pipelines/run_label_check.py
Label complaints yourself first:  streamlit run tools/label_complaints.py
"""
from itertools import combinations

import pandas as pd

from recallradar.evaluation.labels import agreement, grade, read_labels
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_label_check")
MODELS = ["Keyword rules", "TF-IDF + logistic regression", "Embeddings + logistic regression"]


def main() -> None:
    cfg = load_config()
    readers, folder = read_labels(resolve(cfg["paths"]["labelled"])), resolve(cfg["paths"]["processed"])
    pairs = pd.DataFrame([{"reader": a, "second_reader": b, "question": q, **agreement(readers[a][q], readers[b][q])}
                          for a, b in combinations(readers, 2) for q in ("component", "failure")])
    log.info("AGREEMENT\n%s", pairs.round(3).to_string(index=False) if len(pairs) else "only one reader so far")
    source = folder / "classifier_predictions.parquet"
    if not source.exists():
        log.info("No classifier predictions found, run run_text.py to grade the models as well")
        return
    (folder / "trust").mkdir(exist_ok=True)
    predictions = pd.read_parquet(source)
    tables = [grade(d, predictions, MODELS).assign(reader=name) for name, d in readers.items()]
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(folder / "trust" / "labels.csv", index=False)
    log.info("RIGHT COMPONENT ACCORDING TO THE READER\n%s", out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
