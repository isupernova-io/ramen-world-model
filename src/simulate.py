"""Step 3, LOOK AHEAD (2): 1,000 possible tomorrows, every one run through the trained model.

Each future draws the things we don't know yet (snow, road closure, buses), then the model gives
its forecast range for that future, and we draw one value from that range.
Run:  python src/simulate.py
"""
from pathlib import Path
import json, logging, sys, warnings

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import load, ENCODER_DAYS
from src.train import QUANTILES
from data.generate import holidays, P_SNOW_AFTER_NEWS, P_SNOW_NO_NEWS, P_CLOSE

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
MODELS = ROOT / "models"


def load_model():
    model = TemporalFusionTransformer.load_from_checkpoint(MODELS / "tft.ckpt")
    params = torch.load(MODELS / "dataset_params.pt", weights_only=False)
    return model, params


def scenario_for(today):
    """What we believe about tomorrow, from tonight's news and the calendar."""
    tomorrow = today.date + pd.Timedelta(days=1)
    winter = tomorrow.month in (12, 1, 2)
    p_snow = P_SNOW_AFTER_NEWS if today.snow_news else (P_SNOW_NO_NEWS if winter else 0.0)
    return dict(date=tomorrow, p_snow=p_snow, p_close=P_CLOSE, bus_mean=3.0 if tomorrow.dayofweek >= 5 else 1.5)


def simulate(model, params, df, n=1000, seed=0, scenario=None):
    rng = np.random.default_rng(seed)
    today = df.iloc[-1]
    sc = scenario or scenario_for(today)
    t = today.copy()
    t["date"], t["time_idx"] = sc["date"], today.time_idx + 1
    t["dow"], t["month"] = str(sc["date"].dayofweek), str(sc["date"].month)
    t["holiday"] = float(holidays([sc["date"]])[0])
    t["news_yesterday"], t["snow_news"] = float(today.snow_news), 0.0
    t["bowls_last_week"] = float(df.bowls.iloc[-7])
    t["bowls"] = 0.0                                           # unknown: the model fills it in

    snow = (rng.random(n) < sc["p_snow"]).astype(float)
    closed = ((snow == 1) & (rng.random(n) < sc["p_close"])).astype(float)
    buses = rng.poisson(sc["bus_mean"], n).astype(float)

    history = df.iloc[-ENCODER_DAYS:]
    rows = []
    for k in range(n):
        f = t.copy()
        f["snow"], f["road_closed"], f["buses"] = snow[k], closed[k], buses[k]
        g = pd.concat([history, f.to_frame().T], ignore_index=True)
        g["shop"] = f"future_{k:05d}"
        rows.append(g)
    sim = pd.concat(rows, ignore_index=True).astype({c: float for c in ["holiday", "snow_news", "news_yesterday",
                     "bowls_last_week", "snow", "road_closed", "buses", "bowls"]} | {"time_idx": int})
    ds = TimeSeriesDataSet.from_parameters(params, sim, predict=True, stop_randomization=True)
    pred = model.predict(ds.to_dataloader(train=False, batch_size=500, num_workers=0), mode="quantiles",
                         return_index=True, trainer_kwargs=dict(logger=False, enable_progress_bar=False))
    order = pred.index.shop.str[7:].astype(int).to_numpy()     # make sure row k is future k
    q = np.empty((n, len(QUANTILES)))
    q[order] = pred.output[:, 0, :].numpy()
    u = rng.uniform(QUANTILES[0], QUANTILES[-1], n)
    bowls = np.array([np.interp(u[k], QUANTILES, q[k]) for k in range(n)])
    kind = np.where(closed == 1, "Snow, road closed", np.where(snow == 1, "Snow, road open", "No snow"))
    return pd.DataFrame(dict(future=np.arange(n), snow=snow, road_closed=closed, buses=buses, kind=kind,
                             p50=q[:, QUANTILES.index(0.5)], bowls=bowls.round())), sc


def summary(futures, sc):
    b = futures.bowls
    return dict(date=f"{sc['date']:%Y-%m-%d}", p_snow=sc["p_snow"], futures=len(futures),
                p10=int(np.percentile(b, 10)), p50=int(np.percentile(b, 50)), p90=int(np.percentile(b, 90)),
                by_kind={k: dict(share=round(len(g) / len(futures), 2), mean=int(g.bowls.mean()))
                         for k, g in futures.groupby("kind")})


COLORS = {"No snow": "#257de0", "Snow, road open": "#666666", "Snow, road closed": "#ec4647"}


def sc_date(s):
    return pd.Timestamp(s['date']).strftime('%b %d, %Y')


def plot_fan(df, futures, s, path, show=300):
    from src.style import plt, note, date_axis
    hist = df.iloc[-14:]
    fig, (ax, hx) = plt.subplots(1, 2, sharey=True, gridspec_kw=dict(width_ratios=[3, 1.3], wspace=0.04))
    ax.plot(hist.date, hist.bowls, color="#191919", marker="o", markersize=4, label="Actual")
    today, tomorrow = hist.date.iloc[-1], hist.date.iloc[-1] + pd.Timedelta(days=1)
    for kind in COLORS:
        for v in futures.head(show).query("kind == @kind").bowls:
            ax.plot([today, tomorrow], [hist.bowls.iloc[-1], v], color=COLORS[kind], alpha=0.15, lw=1)
        ax.plot([], [], color=COLORS[kind], label=f"{kind} ({(futures.kind == kind).mean():.0%})")
    bins = np.arange(100, 481, 10)
    hx.hist([futures.query("kind == @k").bowls for k in COLORS], bins=bins, stacked=True,
            orientation="horizontal", color=list(COLORS.values()), edgecolor="white", linewidth=0.5)
    for p, name in [(s["p10"], "P10"), (s["p50"], "P50"), (s["p90"], "P90")]:
        hx.axhline(p, color="#191919", lw=1, ls="--")
        hx.text(hx.get_xlim()[1], p, f" {name} {p}", va="center", fontsize=10)
    ax.set_title(f"1,000 possible tomorrows ({sc_date(s)}), each run through the trained model")
    ax.set_ylabel("Bowls per day")
    date_axis(ax)
    ax.legend(loc="upper left", fontsize=10)
    hx.set_xticks([])
    note(ax)
    fig.savefig(path)


if __name__ == "__main__":
    import time
    t0 = time.time()
    df = load()
    model, params = load_model()
    futures, sc = simulate(model, params, df)
    s = summary(futures, sc) | dict(seconds=round(time.time() - t0, 1))
    futures.to_csv(ROOT / "outputs" / "futures.csv", index=False)
    (ROOT / "outputs" / "simulation.json").write_text(json.dumps(s, indent=2))
    plot_fan(df, futures, s, ROOT / "outputs" / "4_fan.png")
    print(json.dumps(s, indent=2))
    print("saved outputs/futures.csv, outputs/simulation.json, outputs/4_fan.png")
