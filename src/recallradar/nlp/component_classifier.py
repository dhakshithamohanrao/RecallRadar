"""Which component failed, from the text alone: three models on a time-held-out test set."""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from recallradar.nlp.tfidf_baseline import keyword_predict, tfidf_model
from recallradar.timeseries.build_series import usable
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("component_classifier")
RARE = {"Other", "Child seats"}          # no real component, or only a few hundred examples


def split_by_time(complaints: pd.DataFrame, cfg: dict, n_train: int = 200_000, n_test: int = 100_000):
    """Train on complaints received in the dev period, test on later ones (positions in the table)."""
    s = cfg["split"]
    ok = complaints.index.isin(usable(complaints).index) & ~complaints["component_group"].isin(RARE)
    when = complaints["received_date"]
    pick = lambda mask, n: np.sort(np.random.default_rng(cfg["seed"]).permutation(np.flatnonzero(mask))[:n])
    return (pick(ok & when.between(s["dev_start"], s["dev_end"]), n_train),
            pick(ok & when.between(s["test_start"], s["test_end"]), n_test))


def scores(truth: pd.DataFrame, pred: np.ndarray) -> dict:
    """Macro F1 on the primary component, and how often the guess is any component the owner ticked."""
    labels = sorted(truth["component_group"].unique())
    any_hit = [p in g.split("|") for p, g in zip(pred, truth["component_groups"])]
    return {"macro_f1": f1_score(truth["component_group"], pred, labels=labels, average="macro", zero_division=0),
            "accuracy": accuracy_score(truth["component_group"], pred), "any_listed": float(np.mean(any_hit))}


def compare_models(complaints: pd.DataFrame, vectors: np.ndarray, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per model, test predictions of every model). Exports the best learned model."""
    tr, te = split_by_time(complaints, cfg)
    train, test = complaints.iloc[tr], complaints.iloc[te]
    log.info("Train: %s complaints 2014-2021, test: %s complaints 2022-2025, %d components",
             f"{len(tr):,}", f"{len(te):,}", train["component_group"].nunique())
    preds = {"Keyword rules": keyword_predict(test["text"])}
    log.info("Training TF-IDF + logistic regression")
    tfidf = tfidf_model(cfg["seed"]).fit(train["text"], train["component_group"])
    preds["TF-IDF + logistic regression"] = tfidf.predict(test["text"])
    log.info("Training logistic regression on embeddings")
    emb = LogisticRegression(C=10, max_iter=400, class_weight="balanced").fit(
        vectors[tr].astype(np.float32), train["component_group"])
    preds["Embeddings + logistic regression"] = emb.predict(vectors[te].astype(np.float32))

    rows = [{"model": name, **scores(test, p)} for name, p in preds.items()]
    for r in rows:
        log.info("%-34s macro F1 %.3f | accuracy %.3f | any listed component %.3f", r["model"],
                 r["macro_f1"], r["accuracy"], r["any_listed"])
    best = max(rows[1:], key=lambda r: r["macro_f1"])["model"]
    models = {"TF-IDF + logistic regression": tfidf, "Embeddings + logistic regression": emb}
    out = resolve(cfg["paths"]["models"])
    joblib.dump(models[best], out / "component_classifier.joblib", compress=3)
    meta = {"exported": best, "trained_on": f"{len(tr)} complaints received 2014-2021",
            "tested_on": f"{len(te)} complaints received 2022-2025", "date": date.today().isoformat(),
            "metrics": {r["model"]: {k: round(v, 4) for k, v in r.items() if k != "model"} for r in rows}}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    table = test[["odi_no", "component_group", "component_groups"]].assign(**preds)
    return pd.DataFrame(rows), table
