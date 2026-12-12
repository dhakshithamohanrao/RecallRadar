"""One canonical name per make and model family, from config/make_aliases.yaml."""
import re

import pandas as pd

from recallradar.utils.config import load_config


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().upper()


def normalise_make(make: str, aliases: dict | None = None) -> str:
    aliases = aliases or load_config("config/make_aliases.yaml")
    m = _squash(make)
    return aliases["makes"].get(m, m)


def normalise_model(make: str, model: str, aliases: dict | None = None) -> str:
    aliases = aliases or load_config("config/make_aliases.yaml")
    out = _squash(model)
    for pattern, repl in aliases["model_rules"]["all"] + aliases["model_rules"].get(make, []):
        out = re.sub(pattern, repl, out).strip()
    return out or _squash(model)


def normalise_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the make and model columns; each distinct pair is computed once."""
    aliases = load_config("config/make_aliases.yaml")
    pairs = df[["make", "model"]].drop_duplicates()
    new_make = {p: normalise_make(p[0], aliases) for p in pairs.itertuples(index=False, name=None)}
    new_model = {p: normalise_model(new_make[p], p[1], aliases) for p in new_make}
    keys = list(zip(df["make"], df["model"]))
    return df.assign(make=[new_make[k] for k in keys], model=[new_model[k] for k in keys])
