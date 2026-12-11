"""Step 2, See: turn the sales log into forecasting features.

Each row is a **target day** d. We plan it on the evening of d-1 ("tonight").
Every feature is grouped by when we know it:

  KNOWN AHEAD      known tonight for tomorrow: calendar, holiday, the snow news, last week's sales
  SCENARIO INPUTS  unknown tonight: snow, road closure, buses. Real values in training;
                   at forecast time the simulation varies them.
  OBSERVED ONLY    known only after the day has happened: bowls (the target)

Timing of the news: in sales.csv, `snow_news` on day t is the evening news *about day t+1*.
So for target day d:
  snow_news_today     = news aired tonight (evening of d-1), the forecast for d
  snow_news_yesterday = news aired the evening before (d-2), the forecast for d-1
The news aired on the evening of d itself is about d+1 and is not known when we plan d, so it is not used.

Last week's sales (bowls on d-7) comes from the observed bowls, but for a one-day-ahead forecast it is
already known tonight, so it sits in the known-ahead group.

Run:  .venv\\Scripts\\python.exe src\\features.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sales.csv"

GROUP_ID = "shop"
TIME_IDX = "time_idx"
TARGET = "bowls"

# --- Feature groups --------------------------------------------------------------------------
KNOWN_AHEAD_CATEGORICALS = ["day_of_week", "month"]
KNOWN_AHEAD_REALS = ["holiday", "snow_news_today", "snow_news_yesterday", "bowls_last_week"]
SCENARIO_INPUTS = ["snow", "road_closed", "buses"]
OBSERVED_ONLY = [TARGET]

FEATURE_GROUPS = {
    "known_ahead": KNOWN_AHEAD_CATEGORICALS + KNOWN_AHEAD_REALS,
    "scenario_inputs": SCENARIO_INPUTS,
    "observed_only": OBSERVED_ONLY,
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# --- Calendar --------------------------------------------------------------------------------
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday of a month (n=-1 for the last one). weekday: Mon=0."""
    days = pd.date_range(f"{year}-{month:02d}-01", periods=31, freq="D")
    days = [d for d in days if d.month == month and d.weekday() == weekday]
    return days[n].date()


def shop_holidays(year: int) -> set[date]:
    """The holidays the shop's log marks: matches the `holiday` column exactly for 2021-2026."""
    return {
        date(year, 1, 1),                 # New Year's Day
        _nth_weekday(year, 5, 0, -1),     # Memorial Day, last Monday of May
        date(year, 7, 4),                 # Independence Day
        _nth_weekday(year, 9, 0, 0),      # Labor Day, first Monday of September
        _nth_weekday(year, 11, 3, 3),     # Thanksgiving, fourth Thursday of November
        date(year, 12, 24),               # Christmas Eve
        date(year, 12, 25),               # Christmas Day
    }


def is_holiday(day) -> int:
    day = pd.Timestamp(day).date()
    return int(day in shop_holidays(day.year))


# --- Building features -----------------------------------------------------------------------
def load_sales(path: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


def build_features(sales: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """One row per target day with every feature group, ready for PyTorch Forecasting.

    The first 7 days have no "last week" and are dropped when dropna=True.
    """
    df = sales.sort_values("date").reset_index(drop=True).copy()
    first = df["date"].iloc[0]

    out = pd.DataFrame({"date": df["date"]})
    out[GROUP_ID] = "ramen"
    out[TIME_IDX] = (df["date"] - first).dt.days.astype(int)

    # Known ahead: calendar (categoricals as strings for the model's embeddings)
    out["day_of_week"] = df["date"].dt.weekday.map(lambda i: DAY_NAMES[i]).astype(str)
    out["month"] = df["date"].dt.month.map(lambda i: MONTH_NAMES[i - 1]).astype(str)
    out["holiday"] = df["holiday"].astype(float)

    # Known ahead: the news, aligned to the day it is about
    out["snow_news_today"] = df["snow_news"].shift(1).astype(float)
    out["snow_news_yesterday"] = df["snow_news"].shift(2).astype(float)

    # Known ahead for a one-day horizon: last week's sales
    out["bowls_last_week"] = df["bowls"].shift(7).astype(float)

    # Scenario inputs
    out["snow"] = df["snow"].astype(float)
    out["road_closed"] = df["road_closed"].astype(float)
    out["buses"] = df["buses"].astype(float)

    # Observed only
    out[TARGET] = df["bowls"].astype(float)

    if dropna:
        out = out.dropna().reset_index(drop=True)
    return out


def tomorrow_row(sales: pd.DataFrame, snow: float, road_closed: float, buses: float) -> pd.DataFrame:
    """The feature row for the day after the last day in `sales`, with a chosen scenario.

    The known-ahead features come from the log (tonight's news, the calendar, last week's sales).
    The scenario inputs are the ones given. Bowls are unknown: set to NaN.
    """
    last = sales["date"].max()
    nxt = last + pd.Timedelta(days=1)
    ext = pd.concat(
        [
            sales,
            pd.DataFrame(
                {
                    "date": [nxt],
                    "bowls": [float("nan")],
                    "holiday": [is_holiday(nxt)],
                    "snow_news": [0],  # tomorrow evening's news: not known, and not used for tomorrow
                    "snow": [snow],
                    "road_closed": [road_closed],
                    "buses": [buses],
                }
            ),
        ],
        ignore_index=True,
    )
    feats = build_features(ext, dropna=False)
    return feats.iloc[[-1]].reset_index(drop=True)


def describe_groups() -> str:
    lines = []
    for name, cols in FEATURE_GROUPS.items():
        lines.append(f"{name:16s} {', '.join(cols)}")
    return "\n".join(lines)


def main() -> None:
    sales = load_sales()

    # Check: the holiday rule reproduces the log's holiday column
    rule = sales["date"].map(is_holiday)
    mismatches = int((rule != sales["holiday"]).sum())

    feats = build_features(sales)
    print("Feature groups")
    print(describe_groups())
    print()
    print(f"Rows: {len(feats):,} target days ({feats.date.min().date()} to {feats.date.max().date()}),"
          f" first 7 days dropped for last week's sales")
    print(f"Holiday rule vs. log: {mismatches} mismatches")
    print()
    print(feats.tail(5).to_string(index=False))
    print()
    t = tomorrow_row(sales, snow=1, road_closed=0, buses=2)
    print("Tomorrow, example scenario (snow, road open, 2 buses):")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
