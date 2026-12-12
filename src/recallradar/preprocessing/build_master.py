"""Build and check the three master tables. Every dropped row is counted and logged."""
import pandas as pd

from recallradar.ingestion.load_complaints import load_complaints
from recallradar.ingestion.load_investigations import load_investigations
from recallradar.ingestion.load_recalls import load_recalls, year_ranges
from recallradar.preprocessing.clean_text import (
    clean_text,
    is_english,
    is_recall_notice,
    mentions_campaign,
)
from recallradar.preprocessing.component_groups import add_component_group, primary_and_all
from recallradar.preprocessing.dedupe import flag_duplicates
from recallradar.preprocessing.normalise_entities import normalise_frame
from recallradar.utils.logger import get_logger

log = get_logger("build_master")
PERSONAL = {"vin", "city", "state", "dealer_name", "dealer_tel", "operator", "owner"}


def _keep(df: pd.DataFrame, mask: pd.Series, why: str) -> pd.DataFrame:
    log.info("  dropped %9s rows: %s", f"{(~mask).sum():,}", why)
    return df[mask]


def top_makes(df: pd.DataFrame, n: int | None) -> list[str]:
    counts = df.drop_duplicates("odi_no")["make"].value_counts()
    return sorted(counts.head(n).index) if n else sorted(counts.index)


def build_complaints(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """One row per complaint (ODI number), with its components merged."""
    scope = cfg["scope"]
    log.info("Complaints")
    df = load_complaints(cfg)
    log.info("  loaded  %9s rows", f"{len(df):,}")
    df = _keep(df, df["product_type"].eq("V"), "not a vehicle")
    df = _keep(df, df["received_date"].between(scope["received_from"], scope["received_to"]),
               "received outside the chosen dates")
    before = df[["make", "model"]].drop_duplicates()
    df = normalise_frame(df)
    makes = top_makes(df, scope["top_makes"])
    df = _keep(df, df["make"].isin(makes), f"make not among the top {scope['top_makes']}")
    df = _keep(df, df["model"].ne(""), "no model name")
    merged = before[normalise_frame(before)["make"].isin(makes).values]
    log.info("  model names: %s spellings -> %s families", f"{len(merged):,}",
             f"{len(df[['make', 'model']].drop_duplicates()):,}")

    df = add_component_group(df).sort_values(["odi_no", "complaint_id"], kind="stable")
    groups = df.groupby("odi_no")["component_group"].agg(list).map(primary_and_all)
    raw = df.groupby("odi_no")["component_raw"].agg(lambda s: "|".join(dict.fromkeys(s)))
    one = df.drop_duplicates("odi_no").set_index("odi_no")
    log.info("  merged  %9s component rows into %s complaints", f"{len(df) - len(one):,}",
             f"{len(one):,}")
    one["component_group"] = groups.str[0]
    one["component_groups"] = groups.str[1]
    one["component_raw"] = raw
    one = one.reset_index()

    bad_year = one["model_year"] > one["received_date"].dt.year + 2
    one.loc[bad_year, "model_year"] = pd.NA
    one["text"] = one["text"].map(clean_text)
    one["is_short"] = one["text"].str.len() < cfg["nlp"]["min_text_chars"]
    one["is_english"] = one["text"].map(is_english)
    one["is_recall_notice"] = one["text"].map(is_recall_notice)
    one["mentions_campaign"] = one["text"].map(mentions_campaign)
    one["is_duplicate"] = flag_duplicates(one)
    for flag in ("is_short", "is_recall_notice", "mentions_campaign", "is_duplicate"):
        log.info("  flagged %9s complaints: %s", f"{one[flag].sum():,}", flag)
    log.info("  flagged %9s complaints: not English", f"{(~one['is_english']).sum():,}")
    cols = ["complaint_id", "odi_no", "received_date", "incident_date", "make", "model",
            "model_year", "component_raw", "component_group", "component_groups", "text", "crash",
            "fire", "injured", "deaths", "is_short", "is_english", "is_recall_notice",
            "mentions_campaign", "is_duplicate"]
    return one[cols].sort_values(["received_date", "odi_no"]).reset_index(drop=True), makes


def build_recalls(cfg: dict, makes: list[str]) -> pd.DataFrame:
    """One row per campaign, make and model."""
    log.info("Recalls")
    df = load_recalls(cfg)
    log.info("  loaded  %9s rows", f"{len(df):,}")
    df = _keep(df, df["product_type"].eq("V"), "not a vehicle (or a broken row)")
    df = _keep(df, df["recall_date"].notna(), "no valid recall date")
    df = _keep(df, df["recall_date"] >= cfg["scope"]["received_from"], "before the chosen dates")
    df = normalise_frame(df)
    df = _keep(df, df["make"].isin(makes) & df["model"].ne(""), "make not in scope")
    df = add_component_group(df)
    out = year_ranges(df, ["campaign_no", "make", "model"],
                      ["recall_date", "component_raw", "influenced_by", "units_affected",
                       "defect_text"])
    out["defect_text"] = out["defect_text"].str.replace(r"\s+", " ", regex=True).str.strip()
    log.info("  kept %s campaigns, %s campaign-model rows", f"{out['campaign_no'].nunique():,}",
             f"{len(out):,}")
    return out.sort_values(["recall_date", "campaign_no", "model"]).reset_index(drop=True)


def build_investigations(cfg: dict, makes: list[str]) -> pd.DataFrame:
    """One row per investigation, make and model."""
    log.info("Investigations")
    df = load_investigations(cfg)
    log.info("  loaded  %9s rows", f"{len(df):,}")
    df = _keep(df, df["open_date"].notna(), "no valid open date")
    df = _keep(df, df["open_date"] >= cfg["scope"]["received_from"], "before the chosen dates")
    df = normalise_frame(df)
    df = _keep(df, df["make"].isin(makes) & df["model"].ne(""), "make not in scope")
    df = add_component_group(df)
    out = year_ranges(df, ["investigation_id", "make", "model"],
                      ["open_date", "component_raw", "campaign_no", "subject"])
    log.info("  kept %s investigations", f"{out['investigation_id'].nunique():,}")
    return out.sort_values(["open_date", "investigation_id", "model"]).reset_index(drop=True)


def check_tables(complaints: pd.DataFrame, recalls: pd.DataFrame, inv: pd.DataFrame,
                 cfg: dict) -> None:
    """Stop the pipeline when a table breaks a rule, with a message that names the rule."""
    last = pd.Timestamp(cfg["scope"]["received_to"])
    rules = {
        "complaint IDs are unique": complaints["odi_no"].is_unique,
        "no complaint is received in the future": complaints["received_date"].max() <= last,
        "every complaint has a make, model and component group":
            complaints[["make", "model", "component_group"]].ne("").all(axis=None),
        "model years are plausible": complaints["model_year"].dropna().between(1950, 2035).all(),
        "recall keys are unique":
            not recalls.duplicated(["campaign_no", "make", "model"]).any(),
        "recall year ranges are ordered": (recalls["year_from"] <= recalls["year_to"]).fillna(True).all(),
        "every recall has a date": recalls["recall_date"].notna().all(),
        "investigation keys are unique":
            not inv.duplicated(["investigation_id", "make", "model"]).any(),
        "no personal columns": not PERSONAL & {c.lower() for t in (complaints, recalls, inv) for c in t},
    }
    failed = [name for name, ok in rules.items() if not ok]
    if failed:
        raise ValueError(f"Master tables break these rules: {failed}")
    log.info("All %d table checks passed", len(rules))
