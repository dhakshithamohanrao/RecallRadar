"""Name issues: class-based TF-IDF keywords, size and the complaints closest to the centre."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# Words that describe the report or the car in general, not the failure.
GENERIC = {"vehicle", "car", "truck", "suv", "contact", "owner", "failure", "failed", "problem", "issue", "recall",
           "dealer", "dealership", "manufacturer", "miles", "mileage", "mph", "driving", "drive", "driven", "drove",
           "time", "times", "said", "told", "stated", "happened", "month", "months", "year", "years", "day", "days",
           "just", "got", "went", "like", "safety", "nhtsa", "warranty", "000", "new", "know", "did", "does", "don",
           "ford", "chevrolet", "chevy", "honda", "toyota", "jeep", "dodge", "hyundai", "nissan", "kia", "gmc", "gm",
           "chrysler", "subaru", "bmw", "volkswagen", "vw", "ram", "tesla", "mercedes", "benz", "mazda", "cadillac",
           "acura", "buick", "pontiac", "audi", "lexus", "lincoln"}


def keywords(texts: pd.Series, issue_ids: pd.Series, top: int = 8) -> pd.Series:
    """The words that set each issue apart from the other issues of the same component."""
    docs = texts.groupby(issue_ids.to_numpy()).agg(" ".join)
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | GENERIC), ngram_range=(1, 2),
                         max_features=60_000, token_pattern=r"(?u)\b[a-zA-Z0-9]{3,}\b", dtype=np.float32)
    m = cv.fit_transform(docs).tocsr()
    size = np.asarray(m.sum(axis=1)).ravel()
    idf = np.log(1 + size.mean() / np.asarray(m.sum(axis=0)).ravel())
    idf[np.asarray(m.sum(axis=0)).ravel() < 3] = 0          # typos and one-off words
    names, out = cv.get_feature_names_out(), []
    for row in range(m.shape[0]):
        r = m.getrow(row)
        picked = []
        for j in r.indices[np.argsort(-r.data * idf[r.indices])]:
            if not any(names[j] in p.split() or p in names[j] for p in picked):
                picked.append(names[j])
            if len(picked) == top:
                break
        out.append(", ".join(picked))
    return pd.Series(out, index=docs.index)


def build_catalogue(complaints: pd.DataFrame, assigned: pd.DataFrame, issues: pd.DataFrame, members: pd.DataFrame,
                    n_examples: int = 5) -> pd.DataFrame:
    """Issue table with keywords, sizes and representative complaints. Names use dev members only."""
    text = complaints.set_index("odi_no")["text"]
    seed = members.merge(issues[["issue_id", "component_group"]], on="issue_id")
    words = pd.concat([keywords(g["odi_no"].map(text), g["issue_id"]) for _, g in seed.groupby("component_group")])
    real = assigned[assigned["issue_id"] != "unassigned"]
    near = members.merge(real[["odi_no", "issue_id", "similarity"]], on=["odi_no", "issue_id"])
    near = near.sort_values("similarity", ascending=False).groupby("issue_id")["odi_no"].agg(lambda s: list(s[:n_examples]))
    return issues.assign(keywords=issues["issue_id"].map(words), size=issues["issue_id"].map(real["issue_id"].value_counts()).fillna(0).astype(int),
                         representative_ids=issues["issue_id"].map(near))
