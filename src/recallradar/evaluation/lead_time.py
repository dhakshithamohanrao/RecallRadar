"""Lead time = recall date minus the date of the first alert on a matched series.

An alert counts as a warning only if it came before the recall and at most `max_lead` months
before it. Without that limit, a stray alert from years ago would look like a brilliant call.
"""
import numpy as np
import pandas as pd


def _first(events: pd.DataFrame, hits: pd.DataFrame) -> pd.Series:
    """First alert per event, as a date column even when there is no hit at all."""
    first = hits.groupby("event_id")["alert_date"].min().to_dict()
    return pd.to_datetime(events["campaign_no"].map(lambda c: first.get(c, pd.NaT)))


def recall_outcomes(recalls: pd.DataFrame, matches: pd.DataFrame, alerts: pd.DataFrame,
                    max_lead: int = 12, late_window: int = 12) -> pd.DataFrame:
    """One row per recall: first alert, lead time in weeks and outcome early, late or missed."""
    ev = recalls[["campaign_no", "recall_date"]].drop_duplicates("campaign_no")
    j = matches.merge(alerts[["series_id", "alert_date"]], on="series_id")
    j = j[j["event_id"].isin(ev["campaign_no"])]
    early = j[(j["alert_date"] < j["event_date"])
              & (j["alert_date"] >= j["event_date"] - pd.DateOffset(months=max_lead))]
    late = j[(j["alert_date"] >= j["event_date"])
             & (j["alert_date"] <= j["event_date"] + pd.DateOffset(months=late_window))]
    out = ev.assign(matched=ev["campaign_no"].isin(matches["event_id"]),
                    first_alert=_first(ev, early),
                    late_alert=_first(ev, late))
    out["outcome"] = np.select([out["first_alert"].notna(), out["late_alert"].notna()],
                               ["early", "late"], "missed")
    first = out["first_alert"].fillna(out["late_alert"])
    out["lead_weeks"] = (out["recall_date"] - first).dt.days / 7
    return out.reset_index(drop=True)


def alert_outcomes(alerts: pd.DataFrame, events: pd.DataFrame, window: int = 12) -> pd.Series:
    """True for alerts followed by a matched recall or investigation within `window` months."""
    a = alerts[["series_id", "alert_date"]].assign(alert=np.arange(len(alerts)))
    j = a.merge(events[["series_id", "event_date"]].drop_duplicates(), on="series_id")
    hit = j[(j["event_date"] > j["alert_date"])
            & (j["event_date"] <= j["alert_date"] + pd.DateOffset(months=window))]
    return pd.Series(a["alert"].isin(hit["alert"]).to_numpy(), index=alerts.index)


def earlier_step(alerts: pd.DataFrame, events: pd.DataFrame, months: int = 12) -> pd.Series:
    """Latest recall or investigation on the same vehicle and component in the months before each
    alert; empty when there was none. Such an alert may repeat a problem that is already known."""
    a = alerts[["series_id", "alert_date"]].assign(alert=np.arange(len(alerts)))
    j = a.merge(events[["series_id", "event_date"]], on="series_id")
    j = j[(j["event_date"] <= j["alert_date"])
          & (j["event_date"] > j["alert_date"] - pd.DateOffset(months=months))]
    latest = j.groupby("alert")["event_date"].max().to_dict()            # a dict, because it may be empty
    return pd.Series(pd.to_datetime([latest.get(i, pd.NaT) for i in a["alert"]]), index=alerts.index, dtype="datetime64[ns]")
