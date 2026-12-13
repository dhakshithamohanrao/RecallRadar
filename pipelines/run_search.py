"""Search in complaints and the small search of the dashboard. Steps "search" and "light" of run_ai.py."""
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recallradar.ai.retrieval import (
    WordIndex,
    fuse,
    load_reader,
    read_again,
    search_scores,
    top,
    without_numbers,
)
from recallradar.evaluation.citations import citing_complaints
from recallradar.evaluation.export import defect
from recallradar.evaluation.metrics import bootstrap_ci
from recallradar.nlp.embeddings import encode, load_model
from recallradar.nlp.issue_text import issue_text, issue_texts
from recallradar.summarization.issue_brief import best_sentence
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

sys.path.insert(0, str(resolve(".")))
from app.components import search as light

log = get_logger("run_search")


class Desk:
    """Tables and models, loaded when a step needs them."""

    def __init__(self, cfg: dict):
        self.cfg, self.ai, self._kept = cfg, cfg["ai"], {}
        self.processed, self.labelled = resolve(cfg["paths"]["processed"]), resolve(cfg["paths"]["labelled"])
        self.out = self.processed / "ai"
        self.out.mkdir(exist_ok=True)

    def keep(self, name, make):
        if name not in self._kept:
            self._kept[name] = make()
        return self._kept[name]

    @property
    def complaints(self) -> pd.DataFrame:
        return self.keep("complaints", lambda: pd.read_parquet(resolve(self.cfg["paths"]["interim"]) / "complaints.parquet").drop(
            columns=["complaint_id", "incident_date", "component_raw"]))

    @property
    def recalls(self) -> pd.DataFrame:
        return self.keep("recalls", lambda: pd.read_parquet(resolve(self.cfg["paths"]["interim"]) / "recalls.parquet"))

    def table(self, name: str) -> pd.DataFrame:
        return self.keep(name, lambda: pd.read_parquet(self.processed / f"{name}.parquet"))

    def vectors(self, odi_no: pd.Series, name: str = "issue_embeddings") -> np.ndarray:
        """Stored vectors of these complaints, without loading the whole file. The monthly refresh keeps no vector file,
        so there the few complaints it needs are read by the model instead."""
        if not (self.processed / f"{name}.npy").exists():
            rows = self.keep("by_odi", lambda: self.complaints.set_index("odi_no")[["text", "make", "model"]]).loc[odi_no]
            return self.encode(issue_texts(rows))
        ids = self.keep(f"{name}_ids", lambda: pd.Index(pd.read_parquet(self.processed / f"{name}_ids.parquet")["odi_no"]))
        return np.load(self.processed / f"{name}.npy", mmap_mode="r")[ids.get_indexer(odi_no)]

    def encode(self, texts: list[str]) -> np.ndarray:
        return encode(texts, self.cfg, self.keep("model", lambda: load_model(self.cfg))).astype(np.float32)

    @property
    def reader(self):
        return self.keep("reader", lambda: load_reader(self.cfg))

    def grouped(self) -> pd.DataFrame:
        """Usable complaints with their issue and the model-year group of their vehicle."""
        def make():
            c, size = self.complaints, self.cfg["series"]["year_bin"]
            c = c[~c["is_short"] & ~c["is_recall_notice"] & ~c["is_duplicate"]].merge(self.table("complaint_family")[["odi_no", "issue_id"]], on="odi_no")
            return c.assign(year_group=(c["model_year"] // size * size).fillna(-1).astype(int))
        return self.keep("grouped", make)

    def centroids(self) -> tuple[pd.DataFrame, np.ndarray]:
        """Monitored issues and the mean vector of their complaints up to 2021."""
        def make():
            issues, c = self.table("monitored_issues").reset_index(drop=True), self.grouped()
            c = c[c["received_date"].le(self.cfg["split"]["dev_end"]) & c["issue_id"].isin(issues["issue_id"])].groupby("issue_id").head(3000)
            v, total = self.vectors(c["odi_no"]).astype(np.float32), np.zeros((len(issues), 384), np.float32)
            np.add.at(total, pd.Index(issues["issue_id"]).get_indexer(c["issue_id"]), v)
            return issues, total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
        return self.keep("centroids", make)

    def save(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        df.to_csv(self.out / f"{name}.csv", index=False)
        log.info("%s\n%s", name, df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        return df


def support(d: Desk, alerts: pd.DataFrame, months: int = 12) -> pd.DataFrame:
    """The complaints behind each warning, all received before it."""
    keys = ["issue_id", "make", "model", "year_group"]
    j = alerts[["alert_id", "alert_date", *keys]].merge(d.grouped()[[*keys, "odi_no", "received_date", "text"]], on=keys)
    return j[(j["received_date"] < j["alert_date"]) & (j["received_date"] >= j["alert_date"] - pd.DateOffset(months=months))].reset_index(drop=True)


def find(d: Desk) -> None:
    """Recall descriptions are the questions; right answers are the complaints that name that recall."""
    c, r = d.complaints, d.recalls.drop_duplicates("campaign_no").set_index("campaign_no")
    cite = citing_complaints(c, d.table("complaint_issue"), set(r.index))
    n = cite.groupby("campaign_no").size()
    q = pd.DataFrame({"campaign_no": n[n >= 5].index})
    q["period"] = np.where(q["campaign_no"].map(r["recall_date"]) <= d.cfg["split"]["dev_end"], "up to 2021", "2022 and later")
    q = q.sample(frac=1, random_state=d.cfg["seed"]).groupby("period").head(300).reset_index(drop=True)
    q["text"] = [issue_text(defect(r.at[k, "defect_text"], 600)) for k in q["campaign_no"]]
    c = c[~c["is_short"] & ~c["is_recall_notice"] & ~c["is_duplicate"] & c["is_english"]]
    wanted = c["odi_no"].isin(cite["odi_no"])
    docs = pd.concat([c[wanted], c[~wanted].sample(d.ai["search_distractors"], random_state=d.cfg["seed"])], ignore_index=True)
    texts = [without_numbers(t) for t in issue_texts(docs)]
    log.info("%d questions, %s complaints to search", len(q), f"{len(docs):,}")
    index, v = WordIndex(texts), d.vectors(docs["odi_no"]).astype(np.float32)
    named = np.flatnonzero(docs["mentions_campaign"])             # their stored vectors were made with the recall number
    v[named] = d.encode([texts[i] for i in named])
    at = pd.Series(np.arange(len(docs)), index=docs["odi_no"])
    right = {k: set(at.reindex(g["odi_no"]).dropna().astype(int)) for k, g in cite[cite["campaign_no"].isin(q["campaign_no"])].groupby("campaign_no")}
    qv = d.encode(q["text"].tolist())
    words, meaning = [top(index.scores(t), 200) for t in q["text"]], [top(v @ x, 200) for x in qv]
    table = lambda lists: pd.DataFrame([search_scores(f, right[k]) for f, k in zip(lists, q["campaign_no"])])
    test = q["period"].ne("up to 2021").to_numpy()
    dev = lambda lists: table(lists).loc[~test, "first_place"].mean()
    mixed = {w: [fuse([a, b], [1 - w, w]) for a, b in zip(words, meaning)] for w in (0.1, 0.2, 0.3, 0.5, 0.7)}
    best = max(mixed, key=lambda w: dev(mixed[w]))
    read = {k: [read_again(d.reader, t, f, texts, k) for t, f in zip(q["text"], mixed[best])] for k in (20, 50, 100)}
    depth = max(read, key=lambda k: dev(read[k]))
    log.info("Chosen on recalls up to 2021: weight of meaning %s, the careful reader gets %d results", best, depth)
    each = {name: table(lists) for name, lists in {"Words (BM25)": words, "Meaning": meaning, "Words + meaning": mixed[best],
                                                      "Words + careful reader": [read_again(d.reader, t, f, texts, depth) for t, f in zip(q["text"], words)], "Words + meaning + careful reader": read[depth]}.items()}
    rows, diff = [], []
    for name, s in each.items():
        for period, m in (("up to 2021", ~test), ("2022 and later", test)):
            low, high = bootstrap_ci(s.loc[m, "hit"])
            rows.append({"method": name, "period": period, "questions": int(m.sum()), **s[m].mean().to_dict(), "low": low, "high": high})
        if name != "Words (BM25)":
            for col in ("hit", "first_place"):
                x = (s[col] - each["Words (BM25)"][col])[test]
                diff.append({"method": name, "measure": col, "better_than_words_by": x.mean(), **dict(zip(("low", "high"), bootstrap_ci(x)))})
    d.save(pd.DataFrame(rows), "search")
    d.save(pd.DataFrame(diff), "search_difference")


# --- the small search of the dashboard -----------------------------------------------------------------------------------
def pack(v: np.ndarray) -> pd.DataFrame:
    scale = np.maximum(np.abs(v).max(axis=1), 1e-9) / 127
    return pd.DataFrame({"scale": scale.astype(np.float32), "vector": [np.round(r / s).astype(np.int8).tobytes() for r, s in zip(v, scale)]})


def learn_words(d: Desk, x, target: np.ndarray, epochs: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """One vector per word, so that the weighted sum of a text comes close to what the sentence model says about it."""
    import torch
    from torch.nn.functional import cross_entropy, normalize
    device, rng = "cuda" if torch.cuda.is_available() else "cpu", np.random.default_rng(d.cfg["seed"])
    torch.manual_seed(d.cfg["seed"])
    basis = np.linalg.svd(target[:50_000], full_matrices=False)[2][:d.ai["light_size"]]   # the directions that carry most
    goal = normalize(torch.tensor(target @ basis.T, device=device), dim=1)
    words = torch.nn.Parameter(0.05 * torch.randn(x.shape[1], d.ai["light_size"], device=device))
    opt = torch.optim.Adam([words], lr=0.02)
    for epoch in range(epochs):
        order, losses = rng.permutation(x.shape[0]), []
        for i in range(0, len(order), 4096):
            b = order[i:i + 4096]
            s = x[b].copy()
            s.data = s.data * (rng.random(s.nnz) < rng.choice([0.15, 0.4, 1.0]))   # hide words: a question is shorter than a complaint
            text = torch.sparse_csr_tensor(torch.tensor(s.indptr, dtype=torch.int64), torch.tensor(s.indices, dtype=torch.int64), torch.tensor(s.data), size=s.shape, device=device)
            out, g = normalize(text @ words, dim=1), goal[torch.tensor(b, device=device)]
            k = min(1024, len(b))
            loss = (1 - (out * g).sum(1)).mean() + 0.3 * cross_entropy(out[:k] @ g[:k].T * 20, torch.arange(k, device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.info("  word vectors, pass %d of %d, loss %.3f", epoch + 1, epochs, np.mean(losses))
    return words.detach().cpu().numpy(), basis


def small(d: Desk) -> None:
    (issues, centre), until = d.centroids(), d.cfg["split"]["dev_end"]
    c = d.complaints[~d.complaints["is_short"] & ~d.complaints["is_duplicate"] & d.complaints["is_english"] & d.complaints["received_date"].le(until)]
    c = c.sample(min(len(c), 300_000), random_state=d.cfg["seed"])
    vec = TfidfVectorizer(analyzer=light.words_of, max_features=d.ai["light_words"], binary=True, dtype=np.float32)
    w, basis = learn_words(d, vec.fit_transform(issue_texts(c)).tocsr(), d.vectors(c["odi_no"]).astype(np.float32))
    table = pd.concat([pd.DataFrame({"word": vec.get_feature_names_out(), "weight": vec.idf_.astype(np.float32)}), pack(w)], axis=1)
    places = pd.concat([issues[["issue_id"]], pack(centre @ basis.T)], axis=1)
    table.to_parquet(d.out / "light_words.parquet", index=False)
    places.to_parquet(d.out / "light_issues.parquet", index=False)

    # Two kinds of questions after 2021: recall texts (their issue is known from citing complaints) and one sentence of a new complaint.
    r = d.recalls.drop_duplicates("campaign_no").set_index("campaign_no")
    links = d.table("recall_links")
    links = links[links["issue_id"].isin(issues["issue_id"]) & links["campaign_no"].map(r["recall_date"]).gt(until)].groupby("campaign_no")["issue_id"].agg(set)
    asked = {"recall description": ([issue_text(defect(r.at[k, "defect_text"], 600)) for k in links.index], links.tolist())}
    g = d.grouped()[d.grouped()["issue_id"].isin(issues["issue_id"])]
    new = g[g["received_date"].gt(until)].sample(1500, random_state=1)
    pairs = [(s, {i}) for t, i in zip(new["text"], new["issue_id"]) if (s := best_sentence(t))]
    asked["one sentence of a complaint"] = ([a for a, _ in pairs], [b for _, b in pairs])
    old = g[g["received_date"].le(until)].groupby("issue_id").head(150)
    joined = old.assign(t=issue_texts(old)).groupby("issue_id")["t"].agg(" ".join).reindex(issues["issue_id"]).fillna("")
    index, ids, quick, rows = WordIndex(joined.tolist()), issues["issue_id"].to_numpy(), light.SmallSearch(table, places), []
    for kind, (qs, truth) in asked.items():
        ranked = {"Words (BM25)": [ids[top(index.scores(t), 100)] for t in qs], "Small search of the dashboard": [quick.rank(t)["issue_id"].to_numpy() for t in qs],
                  "Full sentence model (offline)": [ids[top(centre @ v, 100)] for v in d.encode(qs)]}
        for name, lists in ranked.items():
            s = pd.DataFrame([search_scores(f, t) for f, t in zip(lists, truth)])
            low, high = bootstrap_ci(s["hit"])
            rows.append({"question": kind, "method": name, "asked": len(s), "in_first_10": s["hit"].mean(), "low": low, "high": high, "first_place": s["first_place"].mean()})
    d.save(pd.DataFrame(rows), "light")
