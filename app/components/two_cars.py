"""Pro phase 6: two vehicles side by side, all issues of one component summed per month."""
import pandas as pd
import streamlit as st

from app.components.data_access import meta, table, title_case, year_label


@st.cache_data
def car_months(make: str, model: str, year_group: int, component: str) -> pd.DataFrame:
    s, issues = table("series"), table("issues").set_index("issue_id")["component_group"]
    s = s[(s["make"] == make) & (s["model"] == model) & (s["year_group"] == year_group)]
    if component != "All components":
        s = s[s["issue_id"].map(issues) == component]
    last = pd.Timestamp(meta()["last_complaint"]).to_period("M") - 1
    months = pd.period_range("2013-01", last, freq="M").to_timestamp()
    out = s.groupby("month")[["count", "severe_count"]].sum().reindex(months, fill_value=0)
    return out.rename_axis("month").reset_index()


def pick_car(s: pd.DataFrame, where, key: str, default: tuple[str, str]) -> tuple[str, str, int]:
    makes = sorted(s["make"].unique())
    make = where.selectbox("Make", makes, index=makes.index(default[0]), format_func=title_case, key=f"{key}-make")
    by_model = s[s["make"] == make].groupby("model")["count"].sum().sort_values(ascending=False).index.tolist()
    model = where.selectbox("Model", by_model, index=by_model.index(default[1]) if default[1] in by_model else 0, format_func=title_case,
                            key=f"{key}-model")
    years = s[(s["make"] == make) & (s["model"] == model)].groupby("year_group")["count"].sum().sort_values(ascending=False)
    year = where.selectbox("Model years", years.index.tolist(), format_func=year_label, key=f"{key}-year")
    return make, model, year
