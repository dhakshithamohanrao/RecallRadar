"""Sentence embeddings for all complaints, cached on disk by complaint ID.

Vectors are unit length, so a dot product is the cosine similarity. They are stored as float16
(half the size, no measurable loss) in one array next to the list of complaint IDs.
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("embeddings")


def load_model(cfg: dict):
    """The sentence transformer, on the GPU when there is one. Model files stay in .cache/."""
    os.environ.setdefault("HF_HOME", str(resolve(".cache/huggingface")))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if (resolve(".cache/huggingface") / "hub" / f"models--{cfg['nlp']['embedding_model'].replace('/', '--')}").exists():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")               # already on disk: no need to ask the internet
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(cfg["nlp"]["embedding_model"], device=device, revision=cfg["nlp"]["embedding_revision"])
    if device == "cuda":
        model.half()
    log.info("Model %s on %s, reads up to %d tokens", cfg["nlp"]["embedding_model"], device,
             model.max_seq_length)
    return model


def encode(texts: list[str], cfg: dict, model=None, chunk: int = 50_000) -> np.ndarray:
    model, start, parts = model or load_model(cfg), time.time(), []
    for i in range(0, len(texts), chunk):
        parts.append(model.encode(texts[i:i + chunk], batch_size=cfg["nlp"]["batch_size"],
                                  normalize_embeddings=True, show_progress_bar=False).astype(np.float16))
        done = min(i + chunk, len(texts))
        if len(texts) > chunk:
            log.info("  %s of %s texts, %.0f per second", f"{done:,}", f"{len(texts):,}",
                     done / (time.time() - start))
    return np.vstack(parts)


def _files(cfg: dict, name: str) -> tuple[Path, Path]:
    folder = resolve(cfg["paths"]["processed"])
    return folder / f"{name}.npy", folder / f"{name}_ids.parquet"


def embed_complaints(complaints: pd.DataFrame, cfg: dict, name: str = "embeddings",
                     prepare=None) -> np.ndarray:
    """One vector per complaint, in the order of the table. Only new complaints are encoded.

    `prepare` turns the table into the texts to encode; `name` keeps its cache apart.
    """
    vec_file, id_file = _files(cfg, name)
    known, old = pd.Index([]), None
    if vec_file.exists():
        ids = pd.read_parquet(id_file)
        if ids["model"].iat[0] == cfg["nlp"]["embedding_model"]:
            known, old = pd.Index(ids["odi_no"]), np.load(vec_file)
    new = complaints[~complaints["odi_no"].isin(known)]
    if len(new):
        log.info("Encoding %s new complaints", f"{len(new):,}")
        fresh = encode(prepare(new) if prepare else new["text"].tolist(), cfg)
        all_vec = fresh if old is None else np.vstack([old, fresh])
        known = known.append(pd.Index(new["odi_no"]))
        np.save(vec_file, all_vec)
        pd.DataFrame({"odi_no": known, "model": cfg["nlp"]["embedding_model"]}).to_parquet(id_file, index=False)
        old = all_vec
    return old[known.get_indexer(complaints["odi_no"])]
