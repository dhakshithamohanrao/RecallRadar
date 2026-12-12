"""Flag copied complaints: same make and same text within a week count once."""
import pandas as pd

from recallradar.preprocessing.clean_text import text_key


def flag_duplicates(df: pd.DataFrame, days: int = 7, min_key: int = 40) -> pd.Series:
    """True for every later copy. The first complaint of each group stays False.

    Only looks back in time, so a flag never depends on a future complaint.
    """
    order = df.sort_values(["received_date", "odi_no"], kind="stable")
    key = order["text"].map(text_key)
    gap = order.groupby([order["make"], key])["received_date"].diff()
    dup = (gap <= pd.Timedelta(days=days)) & (key.str.len() >= min_key)
    return dup.reindex(df.index)
