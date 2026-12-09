"""Step 1, OBSERVATION: three years of daily sales for a rest-stop ramen shop.

The data is synthetic. We plant the rules on purpose (see PLAN.md), so later we can check
that the model learned them. Run:  python data/generate.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

START, END = "2023-01-01", "2026-01-15"   # the last day is "today": the news just said snow
RULES = dict(base=200, weekend=40, holiday=30, snow_news=25, snow_open=-30, snow_closed=60, per_bus=12, noise=15)
P_SNOW_AFTER_NEWS, P_SNOW_NO_NEWS, P_CLOSE, P_NEWS = 0.70, 0.03, 0.35, 0.30


def holidays(days):
    """A few fixed holidays: New Year, Memorial Day, July 4, Labor Day, Thanksgiving, Christmas Eve, Christmas."""
    d = pd.Series(days)
    md = d.dt.strftime("%m-%d")
    last_mon_may = (d.dt.month == 5) & (d.dt.dayofweek == 0) & (d.dt.day > 24)
    first_mon_sep = (d.dt.month == 9) & (d.dt.dayofweek == 0) & (d.dt.day <= 7)
    thanksgiving = (d.dt.month == 11) & (d.dt.dayofweek == 3) & d.dt.day.between(22, 28)
    return (md.isin(["01-01", "07-04", "12-24", "12-25"]) | last_mon_may | first_mon_sep | thanksgiving).to_numpy()


def expected_bowls(weekend, holiday, snow_news, snow, road_closed, buses):
    """The planted rules, without noise. Only data/generate.py uses this; the model never sees it."""
    r = RULES
    return (r["base"] + r["weekend"] * weekend + r["holiday"] * holiday + r["snow_news"] * snow_news
            + r["snow_open"] * snow * (1 - road_closed) + r["snow_closed"] * road_closed + r["per_bus"] * buses)


def generate(seed=7):
    rng = np.random.default_rng(seed)
    days = pd.date_range(START, END, freq="D")
    n = len(days)
    winter = days.month.isin([12, 1, 2])
    weekend = (days.dayofweek >= 5).astype(int)

    news = (winter & (rng.random(n) < P_NEWS)).astype(int)        # tonight's news: "snow tomorrow"
    news[-1] = 1                                                   # today: the news says snow
    news_yesterday = np.r_[0, news[:-1]]
    p_snow = np.where(news_yesterday == 1, P_SNOW_AFTER_NEWS, np.where(winter, P_SNOW_NO_NEWS, 0.0))
    snow = (rng.random(n) < p_snow).astype(int)
    road_closed = ((snow == 1) & (rng.random(n) < P_CLOSE)).astype(int)
    holiday = holidays(days).astype(int)
    buses = rng.poisson(np.where(weekend == 1, 3.0, 1.5))

    mean = expected_bowls(weekend, holiday, news, snow, road_closed, buses)
    bowls = np.clip(mean + rng.normal(0, RULES["noise"], n), 20, None).round().astype(int)
    return pd.DataFrame(dict(date=days, bowls=bowls, holiday=holiday, snow_news=news, snow=snow,
                             road_closed=road_closed, buses=buses))


def next_day(raw, rng):
    """One more synthetic day after the last row, with the same planted rules (used by scripts/nightly.py)."""
    last = raw.iloc[-1]
    date = last.date + pd.Timedelta(days=1)
    winter, weekend = date.month in (12, 1, 2), int(date.dayofweek >= 5)
    news = int(winter and rng.random() < P_NEWS)
    p_snow = P_SNOW_AFTER_NEWS if last.snow_news else (P_SNOW_NO_NEWS if winter else 0.0)
    snow = int(rng.random() < p_snow)
    closed = int(snow and rng.random() < P_CLOSE)
    holiday = int(holidays([date])[0])
    buses = int(rng.poisson(3.0 if weekend else 1.5))
    mean = expected_bowls(weekend, holiday, news, snow, closed, buses)
    bowls = int(round(max(20, mean + rng.normal(0, RULES["noise"]))))
    return dict(date=date, bowls=bowls, holiday=holiday, snow_news=news, snow=snow, road_closed=closed, buses=buses)


def plot_winter(df, path):
    from src.style import plt, BLUE, ORANGE, RED, INK2, note, date_axis
    m = df[(df.date >= "2025-01-01") & (df.date < "2025-02-01")]
    fig, ax = plt.subplots()
    ax.plot(m.date, m.bowls, color=BLUE, label="Bowls sold")
    news, snow_open, closed = m[m.snow_news == 1], m[(m.snow == 1) & (m.road_closed == 0)], m[m.road_closed == 1]
    ax.scatter(news.date, news.bowls + 9, marker="v", s=70, color=ORANGE, zorder=3, label="Snow news that night")
    ax.scatter(snow_open.date, snow_open.bowls, s=70, color=INK2, edgecolor="white", lw=2, zorder=3,
               label="Snow, road open")
    ax.scatter(closed.date, closed.bowls, s=90, color=RED, edgecolor="white", lw=2, zorder=3,
               label="Snow, road closed")
    date_axis(ax)
    ax.set_title("One winter month at the rest stop (January 2025)")
    ax.set_ylabel("Bowls per day")
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, 1.0), fontsize=10)
    ax.set_ylim(m.bowls.min() - 15, m.bowls.max() + 45)
    note(ax)
    fig.savefig(path)


if __name__ == "__main__":
    df = generate()
    df.to_csv(ROOT / "data" / "sales.csv", index=False)
    (ROOT / "outputs").mkdir(exist_ok=True)
    plot_winter(df, ROOT / "outputs" / "1_winter_month.png")
    print(f"{len(df)} days, {df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}, mean {df.bowls.mean():.0f} bowls")
    print(f"snow days {df.snow.sum()}, road closed {df.road_closed.sum()}, news days {df.snow_news.sum()}, "
          f"holidays {df.holiday.sum()}")
    print("saved data/sales.csv and outputs/1_winter_month.png")
