"""Step 2, SEE: turn raw days into what the model looks at.

Known ahead (we can write them down for tomorrow): calendar, holiday, last night's news, last week's sales.
Scenario inputs (we don't know them yet, so the simulation tries many values): snow, road closure, buses.
Only observed (never known ahead): today's bowls.
"""
from pathlib import Path

import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet

ROOT = Path(__file__).resolve().parents[1]
ENCODER_DAYS, HORIZON = 28, 1          # look back 4 weeks, forecast 1 day

CALENDAR = ["dow", "month"]                                        # categorical, known ahead
KNOWN = ["holiday", "snow_news", "news_yesterday", "bowls_last_week"]
SCENARIO = ["snow", "road_closed", "buses"]
OBSERVED = ["bowls"]


def load(path=ROOT / "data" / "sales.csv"):
    return add_features(pd.read_csv(path, parse_dates=["date"]))


def add_features(df):
    df = df.sort_values("date").reset_index(drop=True).copy()
    df["dow"] = df.date.dt.dayofweek.astype(str)
    df["month"] = df.date.dt.month.astype(str)
    df["news_yesterday"] = df.snow_news.shift(1).fillna(0)
    df["bowls_last_week"] = df.bowls.shift(7)
    df = df.dropna(subset=["bowls_last_week"]).reset_index(drop=True)
    df["time_idx"] = (df.date - df.date.min()).dt.days
    df["shop"] = "rest_stop"
    for c in KNOWN + SCENARIO + OBSERVED:
        df[c] = df[c].astype(float)
    return df


def make_dataset(df):
    return TimeSeriesDataSet(
        df, time_idx="time_idx", target="bowls", group_ids=["shop"],
        max_encoder_length=ENCODER_DAYS, max_prediction_length=HORIZON,
        time_varying_known_categoricals=CALENDAR,
        time_varying_known_reals=["time_idx"] + KNOWN + SCENARIO,
        time_varying_unknown_reals=OBSERVED,
    )


if __name__ == "__main__":
    df = load()
    print(df[["date", "dow", "month"] + KNOWN + SCENARIO + OBSERVED].tail(8).to_string(index=False))
    print(f"\n{len(df)} rows. Known ahead: {CALENDAR + KNOWN}. Scenario: {SCENARIO}. Observed: {OBSERVED}.")
