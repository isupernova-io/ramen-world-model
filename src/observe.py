"""Step 1, Observation: look at the sales log before modelling anything.

Run:  .venv\\Scripts\\python.exe src\\observe.py

Prints the key facts and saves:
  outputs/observations.json   measured numbers reused by later steps (simulation)
  outputs/winter_month.png    one winter month with news, snow and closures marked
  outputs/bowls_by_weather.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "sales.csv"
OUT = ROOT / "outputs"


def load_sales(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    return df


def measure(df: pd.DataFrame) -> dict:
    """Measure the facts the world model relies on."""
    no_snow = df[df.snow == 0]
    snow_open = df[(df.snow == 1) & (df.road_closed == 0)]
    snow_closed = df[(df.snow == 1) & (df.road_closed == 1)]

    # snow_news on day t is the forecast for day t+1
    snow_next = df.snow.shift(-1)
    has_next = snow_next.notna()
    news = (df.snow_news == 1) & has_next
    no_news = (df.snow_news == 0) & has_next

    return {
        "days": int(len(df)),
        "first_date": df.date.min().date().isoformat(),
        "last_date": df.date.max().date().isoformat(),
        "avg_bowls_all": round(float(df.bowls.mean()), 1),
        "avg_bowls_no_snow": round(float(no_snow.bowls.mean()), 1),
        "avg_bowls_snow_road_open": round(float(snow_open.bowls.mean()), 1),
        "avg_bowls_snow_road_closed": round(float(snow_closed.bowls.mean()), 1),
        "n_no_snow": int(len(no_snow)),
        "n_snow_road_open": int(len(snow_open)),
        "n_snow_road_closed": int(len(snow_closed)),
        "n_snow_news_evenings": int(news.sum()),
        "p_snow_after_news": round(float(snow_next[news].mean()), 4),
        "p_snow_after_no_news": round(float(snow_next[no_news].mean()), 4),
        "p_closed_given_snow": round(float(df.loc[df.snow == 1, "road_closed"].mean()), 4),
        "n_closed_without_snow": int(((df.road_closed == 1) & (df.snow == 0)).sum()),
        "avg_buses": round(float(df.buses.mean()), 3),
    }


def pick_winter_month(df: pd.DataFrame) -> pd.Period:
    """The most eventful winter month (Dec-Feb): most news + snow + closure days, latest on ties."""
    winter = df[df.date.dt.month.isin([12, 1, 2])].copy()
    winter["ym"] = winter.date.dt.to_period("M")
    score = winter.groupby("ym")[["snow_news", "snow", "road_closed"]].sum()
    score["total"] = score.snow_news + score.snow + 2 * score.road_closed
    best = score["total"].max()
    return score[score.total == best].index.max()


def plot_winter_month(df: pd.DataFrame, month: pd.Period, path: Path) -> None:
    m = df[df.date.dt.to_period("M") == month]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(m.date, m.bowls, color="#333", marker="o", ms=4, lw=1.5, label="Bowls sold", zorder=3)

    for d in m.date[m.snow == 1]:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color="#9ecae1", alpha=0.5, lw=0)
    top = m.bowls.max() * 1.08
    news = m[m.snow_news == 1]
    closed = m[m.road_closed == 1]
    ax.scatter(news.date, [top] * len(news), marker="v", s=70, color="#6a51a3", label="Snow news that evening", zorder=4)
    ax.scatter(closed.date, closed.bowls, marker="X", s=140, color="#d62728", label="Road closed", zorder=5)
    ax.plot([], [], color="#9ecae1", lw=8, alpha=0.5, label="Snow day")

    ax.set_ylim(m.bowls.min() * 0.85, top * 1.05)
    ax.set_title(f"Bowls sold, {month.strftime('%B %Y')}: news, snow and road closures")
    ax.set_ylabel("Bowls")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_by_weather(stats: dict, path: Path) -> None:
    labels = ["No snow", "Snow, road open", "Snow, road closed"]
    values = [stats["avg_bowls_no_snow"], stats["avg_bowls_snow_road_open"], stats["avg_bowls_snow_road_closed"]]
    counts = [stats["n_no_snow"], stats["n_snow_road_open"], stats["n_snow_road_closed"]]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, values, color=["#bdbdbd", "#6baed6", "#d62728"])
    for b, v, n in zip(bars, values, counts):
        ax.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}\n({n} days)", ha="center", va="bottom")
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_ylabel("Average bowls per day")
    ax.set_title("Average bowls by weather and road")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load_sales()
    stats = measure(df)
    month = pick_winter_month(df)
    stats["plotted_month"] = str(month)

    plot_winter_month(df, month, OUT / "winter_month.png")
    plot_by_weather(stats, OUT / "bowls_by_weather.png")
    (OUT / "observations.json").write_text(json.dumps(stats, indent=2))

    s = stats
    print(f"Days: {s['days']:,} ({s['first_date']} to {s['last_date']})")
    print(f"Average bowls, all days:          {s['avg_bowls_all']:.1f}")
    print(f"Average bowls, no snow:           {s['avg_bowls_no_snow']:.1f}  ({s['n_no_snow']} days)")
    print(f"Average bowls, snow + road open:  {s['avg_bowls_snow_road_open']:.1f}  ({s['n_snow_road_open']} days)")
    print(f"Average bowls, snow + road closed:{s['avg_bowls_snow_road_closed']:6.1f}  ({s['n_snow_road_closed']} days)")
    print(f"Snow the day after a snow-news evening: {s['p_snow_after_news']:.1%} of {s['n_snow_news_evenings']} evenings")
    print(f"Snow the day after a no-news evening:   {s['p_snow_after_no_news']:.1%}")
    print(f"Road closed on a snow day:              {s['p_closed_given_snow']:.1%}")
    print(f"Road closed without snow:               {s['n_closed_without_snow']} days")
    print(f"Average buses per day:                  {s['avg_buses']:.2f}")
    print(f"Charts and numbers saved to {OUT.relative_to(ROOT)}/ (month plotted: {month.strftime('%B %Y')})")


if __name__ == "__main__":
    main()
