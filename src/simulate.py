"""Step 3b, Look ahead: imagine 1,000 tomorrows and run each one through the trained model.

For tomorrow (the day after the last day in the log):
  snow         ~ Bernoulli(P(snow | tonight's news)), measured in step 1
  road closed  ~ Bernoulli(P(closed | snow)) on snow days, 0 otherwise
  buses        ~ Poisson(average buses in the log)

Every future goes through the trained TFT: the model sees tomorrow's calendar, tonight's news, last
week's sales, the last 28 days and that future's snow, road and buses, and returns its quantile range.
Then one value is drawn from that range (inverse-CDF sampling between the model's quantiles).
The model in eval mode returns exactly the same range for the same inputs, so each distinct
(snow, road, buses) combination is computed once and shared by the futures that have it.

Run:  .venv\\Scripts\\python.exe src\\simulate.py

Saves to outputs/:
  futures.csv          one row per future: scenario, the model's range, the drawn bowls
  futures_summary.json counts and averages by kind of future
  futures.png          the 1,000 futures, colored by no snow / snow + road open / snow + road closed
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pytorch_forecasting import TimeSeriesDataSet  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, load_sales, tomorrow_row  # noqa: E402
from observe import measure  # noqa: E402
from train import (  # noqa: E402
    ENCODER_DAYS,
    MODEL_PATH,
    PARAMS_PATH,
    QUANTILES,
    load_dataset_params,
    load_model,
    predict_quantiles,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

N_FUTURES = 1000
SEED = 7
KINDS = ["No snow", "Snow, road open", "Snow, road closed"]
KIND_COLORS = {"No snow": "#bdbdbd", "Snow, road open": "#6baed6", "Snow, road closed": "#d62728"}
Q_COLS = [f"q{round(q * 100):02d}" for q in QUANTILES]

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning.fabric").setLevel(logging.ERROR)


# --- The measured chances -------------------------------------------------------------------
def measured_chances(sales: pd.DataFrame | None = None) -> dict:
    """P(snow | news), P(snow | no news), P(closed | snow), mean buses: from step 1's file, or measured now."""
    path = OUT / "observations.json"
    if path.exists():
        return json.loads(path.read_text())
    return measure(sales if sales is not None else load_sales())


def tomorrow_chances(sales: pd.DataFrame, obs: dict) -> dict:
    news = int(sales["snow_news"].iloc[-1])
    return {
        "date": (sales["date"].max() + pd.Timedelta(days=1)).date().isoformat(),
        "snow_news_tonight": news,
        "p_snow": obs["p_snow_after_news"] if news else obs["p_snow_after_no_news"],
        "p_closed_given_snow": obs["p_closed_given_snow"],
        "mean_buses": obs["avg_buses"],
    }


# --- Sampling the futures -------------------------------------------------------------------
def sample_scenarios(p_snow: float, p_closed: float, mean_buses: float, n: int = N_FUTURES,
                     seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    snow = rng.random(n) < p_snow
    closed = snow & (rng.random(n) < p_closed)
    buses = rng.poisson(mean_buses, n)
    df = pd.DataFrame({"future": np.arange(1, n + 1), "snow": snow.astype(int),
                       "road_closed": closed.astype(int), "buses": buses.astype(int)})
    df["kind"] = np.select([df.snow == 0, df.road_closed == 0], KINDS[:2], KINDS[2])
    return df


@lru_cache(maxsize=2)
def _load(model_dir: str, mtime: float):
    d = Path(model_dir)
    return load_model(d / MODEL_PATH.name), load_dataset_params(d / PARAMS_PATH.name)


def _model_and_params(model_dir: Path = OUT):
    """The trained model in model_dir; reloaded automatically after a retrain."""
    path = Path(model_dir) / MODEL_PATH.name
    return _load(str(Path(model_dir).resolve()), path.stat().st_mtime)


def model_range(sales: pd.DataFrame, feats: pd.DataFrame, snow: int, road_closed: int, buses: int,
                model_dir: Path = OUT) -> np.ndarray:
    """The trained model's quantile range for the day after `sales` ends, under one scenario."""
    model, params = _model_and_params(model_dir)
    row = tomorrow_row(sales, snow=snow, road_closed=road_closed, buses=buses)
    row["bowls"] = 0.0  # placeholder: the decoder target is not a model input
    window = pd.concat([feats.tail(ENCODER_DAYS), row], ignore_index=True)
    ds = TimeSeriesDataSet.from_parameters(params, window, predict=True, stop_randomization=True)
    q, _ = predict_quantiles(model, ds)
    return np.maximum.accumulate(q[0])  # keep the quantiles in order


def draw_from_range(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Inverse-CDF draw: interpolate between the model's quantiles, extend the tails linearly."""
    levels = np.array(QUANTILES)
    lo_slope = (q[1] - q[0]) / (levels[1] - levels[0])
    hi_slope = (q[-1] - q[-2]) / (levels[-1] - levels[-2])
    x = np.interp(u, levels, q)
    x = np.where(u < levels[0], q[0] - (levels[0] - u) * lo_slope, x)
    x = np.where(u > levels[-1], q[-1] + (u - levels[-1]) * hi_slope, x)
    return x


def simulate(p_snow: float, p_closed: float, mean_buses: float, n: int = N_FUTURES, seed: int = SEED,
             sales: pd.DataFrame | None = None, model_dir: Path = OUT) -> pd.DataFrame:
    """n futures for tomorrow, each with the model's range and one drawn value of bowls."""
    sales = load_sales() if sales is None else sales
    feats = build_features(sales)
    fut = sample_scenarios(p_snow, p_closed, mean_buses, n, seed)

    combos = fut[["snow", "road_closed", "buses"]].drop_duplicates()
    ranges = {}
    for s, c, b in combos.itertuples(index=False):
        ranges[(s, c, b)] = model_range(sales, feats, int(s), int(c), int(b), model_dir)
    q = np.vstack([ranges[k] for k in zip(fut.snow, fut.road_closed, fut.buses)])
    for i, col in enumerate(Q_COLS):
        fut[col] = q[:, i].round(1)

    u = np.random.default_rng(seed + 1).random(n)
    drawn = np.array([draw_from_range(q[i], u[i : i + 1])[0] for i in range(n)])
    fut["bowls"] = np.clip(np.round(drawn), 0, None).astype(int)
    return fut


# --- Reporting ------------------------------------------------------------------------------
def summarize(fut: pd.DataFrame) -> dict:
    by_kind = {}
    for k in KINDS:
        part = fut[fut.kind == k]
        by_kind[k] = {
            "futures": int(len(part)),
            "mean_bowls": round(float(part.bowls.mean()), 1) if len(part) else None,
            "model_median_mean": round(float(part.q50.mean()), 1) if len(part) else None,
        }
    pct = np.percentile(fut.bowls, [5, 25, 50, 67, 75, 95])
    return {
        "futures": int(len(fut)),
        "mean_bowls": round(float(fut.bowls.mean()), 1),
        "percentiles": dict(zip(["p05", "p25", "p50", "p67", "p75", "p95"], [int(round(v)) for v in pct])),
        "by_kind": by_kind,
        "distinct_scenarios_run": int(len(fut[["snow", "road_closed", "buses"]].drop_duplicates())),
    }


def plot_futures(fut: pd.DataFrame, title: str, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), height_ratios=[2.2, 1], sharex=True)
    bins = np.arange(fut.bowls.min() // 5 * 5, fut.bowls.max() + 10, 5)
    data = [fut.bowls[fut.kind == k] for k in KINDS]
    labels = [f"{k} ({len(d)}, avg {d.mean():.0f})" if len(d) else f"{k} (0)" for k, d in zip(KINDS, data)]
    ax1.hist(data, bins=bins, stacked=True, color=[KIND_COLORS[k] for k in KINDS], label=labels,
             edgecolor="white", linewidth=0.4)
    ax1.axvline(fut.bowls.mean(), color="#222", ls="--", lw=1)
    ax1.text(fut.bowls.mean(), ax1.get_ylim()[1] * 0.97, f" overall avg {fut.bowls.mean():.0f}", va="top", fontsize=9)
    ax1.set_ylabel("Futures")
    ax1.set_title(title)
    ax1.legend(fontsize=9, frameon=False)
    ax1.grid(alpha=0.3, axis="y")

    rng = np.random.default_rng(0)
    for i, k in enumerate(KINDS):
        part = fut[fut.kind == k]
        ax2.scatter(part.bowls, i + rng.uniform(-0.3, 0.3, len(part)), s=6, alpha=0.6, color=KIND_COLORS[k])
    ax2.set_yticks(range(len(KINDS)), KINDS)
    ax2.set_xlabel("Bowls sold tomorrow")
    ax2.grid(alpha=0.3, axis="x")
    ax2.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sales = load_sales()
    ch = tomorrow_chances(sales, measured_chances(sales))
    print(f"Tomorrow: {ch['date']}   snow news tonight: {'yes' if ch['snow_news_tonight'] else 'no'}")
    print(f"  P(snow) = {ch['p_snow']:.1%}   P(road closed | snow) = {ch['p_closed_given_snow']:.1%}"
          f"   buses ~ Poisson({ch['mean_buses']:.2f})")

    fut = simulate(ch["p_snow"], ch["p_closed_given_snow"], ch["mean_buses"], sales=sales)
    summary = {"tomorrow": ch, **summarize(fut)}

    fut.to_csv(OUT / "futures.csv", index=False)
    (OUT / "futures_summary.json").write_text(json.dumps(summary, indent=2))
    plot_futures(fut, f"{N_FUTURES:,} futures for {ch['date']} (snow news tonight), each run through the model",
                 OUT / "futures.png")

    print(f"\n{summary['futures']:,} futures, {summary['distinct_scenarios_run']} distinct scenarios run through the model")
    for k, v in summary["by_kind"].items():
        if v["futures"]:
            print(f"  {k:18s} {v['futures']:4d} futures   avg {v['mean_bowls']:6.1f} bowls")
    p = summary["percentiles"]
    print(f"  All futures: avg {summary['mean_bowls']:.1f}; 5% {p['p05']}, median {p['p50']}, 95% {p['p95']}")
    print("Saved outputs/futures.csv, futures_summary.json and futures.png")


if __name__ == "__main__":
    main()
