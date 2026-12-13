"""Pro phase 3: language tools, each measured against a simple method. All of it runs on this computer.

Run from the project root:  python pipelines/run_ai.py            (all steps in order)
                            python pipelines/run_ai.py search     (one step)
Choices are made on recalls and complaints up to 2021, results come from 2022-2025. Tables: data/processed/ai/.
Search and the small search of the dashboard live in run_search.py.
"""
import sys
import time

import numpy as np
import pandas as pd
from run_search import Desk, find, small, support
from sklearn.feature_extraction.text import TfidfVectorizer

from recallradar.ai import judge
from recallradar.ai.extraction import DESCRIBED, NONE, by_meaning, extract, fill_by_meaning
from recallradar.ai.guards import looks_like_steering
from recallradar.evaluation.export import defect, publishable
from recallradar.evaluation.metrics import bootstrap_ci
from recallradar.nlp import few_shot
from recallradar.nlp.component_classifier import scores, split_by_time
from recallradar.nlp.issue_text import issue_text, readable_text
from recallradar.preprocessing.clean_text import remove_names, text_key
from recallradar.preprocessing.dedupe import near_copies
from recallradar.summarization.issue_brief import brief, check, typical
from recallradar.timeseries import topics
from recallradar.utils.config import load_config
from recallradar.utils.logger import get_logger
from recallradar.utils.paths import resolve

log = get_logger("run_ai")


# --- copied complaints ---------------------------------------------------------------------------------------------------
def altered(text: str, kind: str, rng) -> str:
    """The same complaint as a careless or hurried person would send it again."""
    words, parts = text.split(), text.split(". ")
    if kind == "typing errors":
        for i in rng.choice(len(words), max(1, len(words) // 12), replace=False):
            w = words[i]
            if len(w) > 3:
                k = rng.integers(1, len(w) - 1)
                words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2:]
        return " ".join(words)
    return {"other case and commas": text.upper().replace(",", ""), "one sentence more": text + " Please look into this before somebody gets hurt.",
            "a fifth removed": " ".join(words[:int(len(words) * 0.8)]),
            "sentences in another order": ". ".join(parts[k] for k in rng.permutation(len(parts)))}[kind]


def copies(d: Desk) -> None:
    c = d.complaints
    base = c[~c["is_short"] & ~c["is_recall_notice"] & ~c["is_duplicate"]].reset_index(drop=True)
    args = {"days": d.ai["copy_days"], "min_similarity": d.ai["copy_similarity"], "min_overlap": d.ai["copy_overlap"],
            "hotline_overlap": d.ai["copy_overlap_hotline"]}
    rng, rows = np.random.default_rng(d.cfg["seed"]), []
    sample = base[base["text"].str.len().between(120, 1500)].sample(1500, random_state=d.cfg["seed"])
    n = len(sample)
    for kind in ("other case and commas", "typing errors", "one sentence more", "a fifth removed", "sentences in another order"):
        twin = sample.assign(text=[altered(t, kind, rng) for t in sample["text"]], odi_no=[f"copy{i}" for i in range(n)],
                             received_date=sample["received_date"] + pd.Timedelta(days=3))
        v = np.vstack([d.vectors(sample["odi_no"], "embeddings"), d.encode(twin["text"].tolist())])
        hit = near_copies(pd.concat([sample, twin], ignore_index=True), v, **args)
        rows.append({"change": kind, "copies": n, "exact_rule": np.mean([text_key(a) == text_key(b) for a, b in zip(sample["text"], twin["text"])]),
                     "near_copies": hit["of"].eq(hit["copy"] - n).sum() / n})
    d.save(pd.DataFrame(rows), "copies_planted")
    start = time.time()
    hit = near_copies(base, d.vectors(base["odi_no"], "embeddings"), **args)
    log.info("%s changed copies among %s complaints (%.0f s); exact copies already removed: %s", f"{len(hit):,}", f"{len(base):,}", time.time() - start,
             f"{c['is_duplicate'].sum():,}")
    ids, text = base["odi_no"].to_numpy(), base["text"].to_numpy()
    hit["odi_no"], hit["of_odi_no"] = ids[hit["copy"]], ids[hit["of"]]
    hit.drop(columns=["copy", "of"]).to_parquet(d.out / "near_copies.parquet", index=False)
    pairs = hit.sample(min(60, len(hit)), random_state=6).sort_values("overlap")
    pairs.assign(a=text[pairs["of"]], b=text[pairs["copy"]]).to_csv(d.out / "copies_to_check.csv", index=False)
    # Would a warning change? Count its complaints again without the copies.
    s = support(d, d.table("alerts"), months=3)
    k = s["odi_no"].isin(hit["odi_no"]).groupby(s["alert_id"]).agg(["size", "sum"])
    below = (k["size"] >= d.cfg["detection"]["min_recent"]) & (k["size"] - k["sum"] < d.cfg["detection"]["min_recent"])
    d.save(pd.DataFrame([{"complaints": len(base), "changed_copies": len(hit), "share": len(hit) / len(base), "warnings": len(k),
                          "warnings_with_a_copy": int((k["sum"] > 0).sum()), "warnings_lost_without": int(below.sum())}]), "copies_real")


# --- matching a recall to an issue, and checking that an issue is one failure --------------------------------------------
def judges(d: Desk) -> None:
    issues, _ = d.centroids()
    r = d.recalls.drop_duplicates("campaign_no").set_index("campaign_no")
    every, text = d.table("issues").set_index("issue_id"), d.complaints.set_index("odi_no")[["text", "make", "model"]]
    ask = lambda numbers: [issue_text(defect(r.at[k, "defect_text"], 600)) for k in numbers]

    def examples_of(issue_id):
        return [issue_text(*text.loc[i]) for i in every.at[issue_id, "representative_ids"] if i in text.index][:5]

    def methods(qs, issue_ids):
        ex = [examples_of(i) for i in issue_ids]
        qv, flat, at, sim = d.encode(qs), d.encode([t for e in ex for t in e]), 0, []
        for k, e in enumerate(ex):
            sim.append(np.sort(flat[at:at + len(e)] @ qv[k])[-3:].mean())
            at += len(e)
        joined = [" ".join(e) for e in ex]
        m = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit(joined + qs)
        words = np.asarray(m.transform(qs).multiply(m.transform(joined)).sum(axis=1)).ravel()
        return {"Shared words": words, "Similar meaning": np.array(sim), "Careful reader": judge.reader_scores(d.reader, qs, ex)}

    rows = []

    def note(test, found, truth, right=None):
        for name, s in found.items():
            a, low, high = judge.auc_range(s, truth, runs=1000)
            rows.append({"test": test, "cases": len(truth), "method": name, "auc": a, "low": low, "high": high,
                         "right": right(s) if right else judge.leave_one_out(s, truth)})

    hand = pd.read_csv(d.labelled / "match_check.csv").query("same_failure != 'related'")
    note("hand-checked pairs", methods(ask(hand["campaign_no"]), hand["issue_id"]), hand["same_failure"].eq("yes").to_numpy())
    # A larger test: the issue named by citing complaints against another issue of the same component.
    links = d.table("recall_links")
    linked = links.groupby("campaign_no")["issue_id"].agg(set)
    links = links[links["issue_id"].isin(issues["issue_id"])].sort_values("citing", ascending=False).drop_duplicates("campaign_no")
    groups, rng = issues.groupby("component_group")["issue_id"].agg(list), np.random.default_rng(d.cfg["seed"])
    links["other"] = [rng.choice([i for i in groups[every.at[i0, "component_group"]] if i not in linked[k]] or [""]) for k, i0 in zip(links["campaign_no"], links["issue_id"])]
    links, n = links[links["other"].ne("")], int(links["other"].ne("").sum())
    note("pairs from citing complaints", methods(ask(links["campaign_no"]) * 2, [*links["issue_id"], *links["other"]]), np.repeat([True, False], n),
         right=lambda s: float(np.mean(s[:n] > s[n:])))
    # Is an issue one failure? 100 hand labels.
    lab = pd.read_csv(d.labelled / "cluster_validation.csv")
    assigned, size, tight, reads = d.table("complaint_issue"), [], [], []
    for i in lab["issue_id"]:
        ids = assigned.loc[assigned["issue_id"].eq(i), "odi_no"]
        v = d.vectors(ids.sample(min(len(ids), 300), random_state=0)).astype(np.float32)
        s = v @ v.T
        tight.append((s.sum() - np.trace(s)) / max(len(v) * (len(v) - 1), 1))
        size.append(-len(ids))
        t = [issue_text(*text.loc[o]) for o in ids.sample(min(len(ids), 6), random_state=0)]
        reads.append(judge.reader_scores(d.reader, t, [t[:k] + t[k + 1:] for k in range(len(t))], keep=5).mean())
    note("100 hand-checked issues", {"Small groups are better": np.array(size), "Similar meaning": np.array(tight), "Careful reader": np.array(reads)},
         lab["coherent"].eq("yes").to_numpy())
    d.save(pd.DataFrame(rows), "judges")


# --- part, symptom and consequence ---------------------------------------------------------------------------------------
def extraction(d: Desk) -> None:
    lab = pd.read_csv(d.labelled / "extraction_labels.csv", dtype=str).fillna("")
    texts = pd.read_csv(d.labelled / "test_set.csv", dtype={"odi_no": str}).set_index("odi_no")["text"].reindex(lab["odi_no"]).tolist()
    tune, test = lab["used_for"].eq("tuning").to_numpy(), lab["used_for"].eq("test").to_numpy()
    f, v, rows = pd.DataFrame([extract(t).as_dict() for t in texts]), d.encode(texts), []

    def note(field, name, ok):
        ok = np.asarray(ok, float)
        low, high = bootstrap_ci(pd.Series(ok[test]))
        rows.append({"field": field, "method": name, "tuning": ok[tune].mean(), "test": ok[test].mean(), "low": low, "high": high})

    for col in ("part", "symptom"):
        truth = [set(x.split("|")) for x in lab[col]]
        meaning = by_meaning(v, d.encode(list(DESCRIBED[col].values())), list(DESCRIBED[col]))
        first = lab.loc[tune, col].str.split("|").str[0].to_numpy()
        near = v @ v[tune].T
        near[np.flatnonzero(tune), np.arange(tune.sum())] = -1     # a tuning text may not copy its own label
        for name, p in (("Most frequent answer", [pd.Series(first).mode().iat[0]] * len(lab)), ("Like the most similar labelled complaint", first[near.argmax(axis=1)]),
                        ("Closest description by meaning", meaning), ("Word rules", f[col]), ("Word rules, gaps filled by meaning", fill_by_meaning(f[col], meaning))):
            note(col, name, [a in t for a, t in zip(p, truth)])
    note("consequence", "Most frequent answer", [NONE in t.split("|") for t in lab["consequence"]])
    note("consequence", "Word rules", [a in t.split("|") for a, t in zip(f["consequence"], lab["consequence"])])
    note("speed", "Word rules", [(str(int(a)) if pd.notna(a) else "") in t.split("|") for a, t in zip(f["speed_mph"], lab["speed_mph"])])
    got, want = [[set(x.split("|")) - {""} for x in col] for col in (f["conditions"][test], lab["conditions"][test])]
    hit = sum(len(a & b) for a, b in zip(got, want))
    for name, share in (("found ones that are right", hit / sum(map(len, got))), ("real ones that are found", hit / sum(map(len, want)))):
        rows.append({"field": "conditions", "method": f"Word rules: {name}", "test": share})
    d.save(pd.DataFrame(rows), "extraction")


# --- how many examples does a component model need -----------------------------------------------------------------------
def examples(d: Desk) -> None:
    c = d.complaints.reset_index(drop=True)
    tr, te = split_by_time(c, d.cfg)
    train, full_test = c.iloc[tr], c.iloc[te]
    test = full_test.sample(20_000, random_state=1)
    x, xt = d.vectors(train["odi_no"], "embeddings"), d.vectors(test["odi_no"], "embeddings")
    t, tt, y, rows = train["text"].to_numpy(), test["text"].tolist(), train["component_group"].to_numpy(), []
    names = sorted(np.unique(y))

    def note(model, n, pred):
        rows.append({"model": model, "examples_per_component": n, **scores(test, pred)})
        log.info("%-24s %4d examples: macro F1 %.3f", model, n, rows[-1]["macro_f1"])

    note("Description only", 0, few_shot.by_description(xt, d.encode([f"a problem with the {n.lower()} of the car" for n in names]), names))
    for n in (8, 16, 32, 64, 256):
        for seed in range(3):
            i = few_shot.pick_examples(y, n, seed)
            note("Word counts", n, few_shot.from_words(t[i], y[i], tt, seed))
            note("Sentence vectors", n, few_shot.from_vectors(x[i], y[i], xt))
            if n >= 16:
                note("Fine-tuned small model", n, few_shot.fine_tune(list(t[i]), y[i], tt, d.cfg, epochs=max(3, min(12, 640 // n)), seed=seed, batch=32))
    d.save(pd.DataFrame(rows).groupby(["model", "examples_per_component"], as_index=False).mean(numeric_only=True), "examples")
    log.info("Training the small model on all %s complaints", f"{len(tr):,}")
    pred = few_shot.fine_tune(list(t), y, full_test["text"].tolist(), d.cfg, epochs=3, rate=6e-5, tokens=200, log=log)
    out = pd.concat([pd.read_csv(d.processed / "classifier_results.csv"), pd.DataFrame([{"model": "Fine-tuned small model", **scores(full_test, pred)}])], ignore_index=True)
    # The 200 complaints read by hand: does it also agree better with a careful person?
    hand = pd.read_csv(d.labelled / "labels_ai_assistant.csv", dtype={"odi_no": str}).set_index("odi_no")["component"]
    all_pred = d.table("classifier_predictions").merge(pd.DataFrame({"odi_no": full_test["odi_no"], "Fine-tuned small model": pred}), on="odi_no", how="left")
    all_pred = all_pred.assign(odi_no=all_pred["odi_no"].astype(str)).set_index("odi_no")
    both = hand[hand.ne("No component named")].index.intersection(all_pred.index)
    out["hand_checked"], out["equal_to_hand_label"] = len(both), [float(all_pred.loc[both, m].eq(hand[both]).mean()) for m in out["model"]]
    d.save(out, "full_training")


# --- new, growing and fading problems ------------------------------------------------------------------------------------
def trends(d: Desk) -> None:
    c = d.complaints[~d.complaints["is_duplicate"] & ~d.complaints["is_recall_notice"]][["odi_no", "received_date"]]
    fam = c.merge(d.table("complaint_family")[["odi_no", "issue_id"]], on="odi_no")
    fam = fam[fam["issue_id"].isin(d.table("monitored_issues")["issue_id"])]
    counts, total, rows = topics.issue_months(fam["issue_id"], fam["received_date"]), c["received_date"].dt.to_period("M").value_counts(), []
    share = lambda months: counts.reindex(columns=months, fill_value=0).sum(axis=1).to_numpy() / total.reindex(months, fill_value=0).sum()
    for year in range(2016, 2025):
        end = pd.Period(f"{year}-12", "M")
        s = topics.states(counts, total, end)
        ahead, now, past = share([end + k for k in range(1, 13)]), share([end - k for k in range(12)]), share([end - k for k in range(12, 36)])
        rows.append(s.assign(still_above=ahead > 1.2 * past, rises_again=ahead > now, when="2016-2020" if year <= 2020 else "2021-2024"))
    a = pd.concat(rows)
    d.save(a.groupby(["when", "state"]).agg(issues=("issue_id", "size"), still_above=("still_above", "mean"), rises_again=("rises_again", "mean")).reset_index(), "topics_check")
    now = topics.states(counts, total, pd.Period(d.cfg["series"]["last_month"], "M"))
    now.to_parquet(d.out / "topics.parquet", index=False)
    log.info("Today: %s", now["state"].value_counts().to_dict())


# --- briefs --------------------------------------------------------------------------------------------------------------
def write_briefs(d: Desk, alerts: pd.DataFrame, compare: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, int, np.ndarray]:
    """Facts and quotes of each warning; with `compare`, also how well the chosen complaints describe the next 6 months."""
    alerts = alerts.set_index("alert_id")
    s, start = support(d, alerts.reset_index()), time.time()
    uniq = s.drop_duplicates("odi_no")
    s = s.merge(pd.DataFrame([extract(t).as_dict() for t in uniq["text"]]).assign(odi_no=uniq["odi_no"].to_numpy()), on="odi_no")
    log.info("Facts of %s complaints in %.0f s", f"{len(uniq):,}", time.time() - start)
    keys = ["issue_id", "make", "model", "year_group"]
    later = dict(list(d.grouped()[[*keys, "odi_no", "received_date"]].groupby(keys))) if compare else {}
    made, quotes, wrong, compared = [], [], 0, []
    for alert_id, f in s.groupby("alert_id"):
        f = f.sort_values("received_date", ignore_index=True)
        v, w = d.vectors(f["odi_no"]).astype(np.float32), alerts.loc[alert_id]
        fact, q = brief(f, v)
        wrong += bool(check(fact, q, f))
        made.append({"alert_id": alert_id, **fact})
        quotes += [{"alert_id": alert_id, **x} for x in q]
        if not compare:
            continue
        g = later[tuple(w[keys])]
        g = g[g["received_date"].between(w["alert_date"], w["alert_date"] + pd.DateOffset(months=6))]
        if len(g) >= 3 and len(f) >= 4:                            # do the chosen ones also describe what came next?
            ahead = d.vectors(g["odi_no"]).astype(np.float32).mean(axis=0)
            some = np.random.default_rng(len(compared)).choice(len(f), 3, replace=False)
            compared.append([float((v[i] @ ahead).mean()) for i in (typical(v), [-3, -2, -1], some)])
    return pd.DataFrame(made), pd.DataFrame(quotes), wrong, np.array(compared)


def briefs(d: Desk) -> None:
    made, quotes, wrong, m = write_briefs(d, d.table("alerts"))
    made.to_parquet(d.out / "briefs.parquet", index=False)
    quotes.to_parquet(d.out / "brief_quotes.parquet", index=False)
    low, high = bootstrap_ci(pd.Series(m[:, 0] - m[:, 1]))
    d.save(pd.DataFrame([{"briefs": len(made), "quotes": len(quotes), "briefs_with_a_wrong_fact": wrong, "warnings_compared": len(m), "typical": m[:, 0].mean(),
                          "newest": m[:, 1].mean(), "random": m[:, 2].mean(), "typical_minus_newest": (m[:, 0] - m[:, 1]).mean(), "low": low, "high": high,
                          "typical_is_closer": (m[:, 0] > m[:, 1]).mean()}]), "briefs_check")


def new_briefs(d: Desk) -> None:
    """Monthly refresh: published warnings keep their brief (found by vehicle, issue and month, as numbers may move up),
    and only new warnings get one. The complaints behind a published warning all came before it, so its brief is the same."""
    art, keys = resolve(d.cfg["paths"]["artifacts"]), ["issue_id", "make", "model", "year_group", "alert_month"]
    alerts = d.table("alerts")
    old = pd.read_parquet(art / "alerts.parquet")[["alert_id", *keys]].astype({"alert_month": str})
    now = alerts[["alert_id", *keys]].astype({"alert_month": str})
    rename = old.merge(now, on=keys, suffixes=("_old", "")).set_index("alert_id_old")["alert_id"]
    kept = [pd.read_parquet(art / f"{name}.parquet").pipe(lambda t: t[t["alert_id"].isin(rename.index)]).assign(
        alert_id=lambda t: t["alert_id"].map(rename)) for name in ("ai_briefs", "ai_quotes")]
    todo = alerts[~alerts["alert_id"].isin(kept[0]["alert_id"])]
    made, quotes, wrong, _ = write_briefs(d, todo, compare=False)
    pd.concat([kept[0], made], ignore_index=True).sort_values("alert_id").to_parquet(d.out / "briefs.parquet", index=False)
    pd.concat([kept[1], quotes], ignore_index=True).sort_values(["alert_id"], kind="stable").to_parquet(d.out / "brief_quotes.parquet", index=False)
    log.info("Briefs: %d kept, %d new (%d with a wrong fact)", len(kept[0]), len(made), wrong, extra={"kept": len(kept[0]), "new": len(made)})


# --- privacy and strange texts -------------------------------------------------------------------------------------------
def privacy(d: Desk) -> None:
    c = d.complaints[["odi_no", "text"]]
    strange = c[[looks_like_steering(t) for t in c["text"]]]
    for t in strange["text"].head(12):
        log.info("Looks like an instruction: %s", readable_text(t)[:160])
    sample, quotes = c["text"].sample(100_000, random_state=d.cfg["seed"]), pd.read_parquet(d.out / "brief_quotes.parquet")
    raw = [readable_text(t) for t in c.loc[c["odi_no"].isin(quotes["odi_no"]), "text"]]
    d.save(pd.DataFrame([{"complaints": len(c), "texts_like_an_instruction": len(strange), "names_hidden_per_100000": sum(remove_names(t) != t for t in sample),
                          "complaints_quoted": len(raw), "of_them_with_a_name_hidden": sum(remove_names(t) != t for t in raw),
                          "quotes_with_something_left_to_hide": sum(publishable(q) != q for q in quotes["quote"])}]), "privacy")


STEPS = {"copies": copies, "search": find, "light": small, "judges": judges, "extraction": extraction, "topics": trends, "briefs": briefs, "new_briefs": new_briefs, "privacy": privacy, "examples": examples}


def main() -> None:
    chosen, desk, costs = sys.argv[1:] or list(STEPS), Desk(load_config()), []
    for name in chosen:
        log.info("=== %s ===", name)
        start = time.time()
        STEPS[name](desk)
        costs.append({"step": name, "minutes": round((time.time() - start) / 60, 1), "paid_calls": 0, "cost_usd": 0.0})
    path = desk.out / "costs.csv"
    old = [pd.read_csv(path).query("step not in @chosen")] if path.exists() else []
    pd.concat([*old, pd.DataFrame(costs)]).to_csv(path, index=False)
    log.info("Done. Nothing was sent to a paid service.")


if __name__ == "__main__":
    main()
