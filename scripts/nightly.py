"""Step 6, USE: run every night. Add today's sales, check yesterday's forecast, retrain on Sunday nights,
plan tomorrow, and warn when the forecast keeps missing in the same direction.

The alarm looks at the 7-day average of (forecast - actual). Single days miss both ways (the weather was not
known the night before), so they cancel out. When the world changes, the misses pile up on one side.

Real use:   python scripts/nightly.py                 (after today's sales row is added to data/sales.csv)
Demo:       python scripts/nightly.py --demo 21 --world-changes-after 10
            Makes up 21 nights of synthetic sales in a copy of the data. After night 10 a new highway
            exit opens and 60 fewer customers stop by, so you can watch the alarm go off.
"""
from pathlib import Path
import argparse, json, logging, shutil, sys, warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.generate import next_day
from src.features import add_features
from src.simulate import load_model, simulate, summary
from src.decide import profit_curve, choose
from src import train

warnings.filterwarnings("ignore")
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
ALARM_FACTOR, WINDOW = 2.0, 7


def night(sales_path, log_path, rng=None, shift=0, retrain=True):
    raw = pd.read_csv(sales_path, parse_dates=["date"])
    if rng is not None:                                   # demo: make up today's sales
        row = next_day(raw, rng)
        row["bowls"] = max(20, row["bowls"] + shift)
        raw = pd.concat([raw, pd.DataFrame([row])], ignore_index=True)
        raw.to_csv(sales_path, index=False)
    today = raw.iloc[-1]

    log = pd.read_csv(log_path, parse_dates=["date"]) if log_path.exists() else pd.DataFrame(
        columns=["date", "p10", "p50", "p90", "prep", "actual", "error"])
    hit = log.date == today.date
    log.loc[hit, "actual"] = today.bowls
    log.loc[hit, "error"] = log.loc[hit, "p50"] - today.bowls          # + = forecast too high

    df = add_features(raw)
    if retrain and today.date.dayofweek == 6:            # Sunday night: retrain for the new week
        print(f"{today.date:%Y-%m-%d}: weekly retrain")
        train.main(df)
    model, params = load_model()
    futures, sc = simulate(model, params, df, n=1000, seed=int(today.date.strftime("%Y%m%d")))
    s, best = summary(futures, sc), choose(profit_curve(futures.bowls))
    log = pd.concat([log, pd.DataFrame([dict(date=sc["date"], p10=s["p10"], p50=s["p50"], p90=s["p90"],
                                             prep=int(best.prep))])], ignore_index=True)
    log.to_csv(log_path, index=False)

    valid_mae = json.loads((ROOT / "outputs" / "metrics.json").read_text())["mae"]
    recent = log.dropna(subset=["error"]).tail(WINDOW)
    gap7 = recent.error.astype(float).mean() if len(recent) == WINDOW else float("nan")
    alarm = abs(gap7) > ALARM_FACTOR * valid_mae
    print(f"{today.date:%Y-%m-%d}: sold {int(today.bowls)}. Tomorrow: prep {int(best.prep)} "
          f"(P50 {s['p50']}). 7-day average miss {gap7:+.1f}, alarm at +/-{ALARM_FACTOR * valid_mae:.0f}"
          + ("  <-- WARNING: the forecast keeps missing; check what changed and retrain" if alarm else ""))
    return alarm


def plot_monitor(log_path, valid_mae, path, changed=None):
    from src.style import plt, BLUE, ORANGE, RED, INK2, note, date_axis
    log = pd.read_csv(log_path, parse_dates=["date"]).dropna(subset=["actual"])
    gap7 = log.error.astype(float).rolling(WINDOW).mean()
    line = ALARM_FACTOR * valid_mae
    fig, (ax, ex) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), gridspec_kw=dict(height_ratios=[2, 1]))
    ax.fill_between(log.date, log.p10, log.p90, color=BLUE, alpha=0.15, lw=0, label="Forecast range (P10 to P90)")
    ax.plot(log.date, log.p50, color=BLUE, label="Forecast (P50)")
    ax.plot(log.date, log.actual, color=ORANGE, marker="o", markersize=4, label="Actual")
    ax.set_title("Every night: forecast tomorrow, then check it")
    ax.legend(loc="lower left", ncol=3, fontsize=10)
    ax.set_ylabel("Bowls")
    ex.axhline(0, color=INK2, lw=1)
    ex.plot(log.date, gap7, color="#191919", label=f"{WINDOW}-day average miss (forecast minus actual)")
    for y in (line, -line):
        ex.axhline(y, color=RED, ls="--", lw=1.5, label=f"Alarm line ({ALARM_FACTOR:.0f} x validation error)" if y > 0 else None)
    over = gap7.abs() > line
    ex.scatter(log.date[over], gap7[over], color=RED, s=50, zorder=3)
    if changed is not None:
        for a in (ax, ex):
            a.axvline(changed, color=INK2, lw=1)
        ax.text(changed, ax.get_ylim()[1], " new highway exit opens", va="top", fontsize=11, color=INK2)
    ex.set_ylabel("Miss (bowls)")
    ex.legend(loc="upper left", fontsize=9)
    ex.set_ylim(-line * 1.6, max(line * 1.6, gap7.max() * 1.15))
    ax.set_ylim(top=ax.get_ylim()[1] + 25)
    date_axis(ex, 3)
    note(ex, "Synthetic data. The change is planted to show the alarm.", y=-0.42)
    fig.savefig(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=int, default=0, help="make up this many nights of sales in a copy of the data")
    ap.add_argument("--world-changes-after", type=int, default=0, help="demo: night after which 60 fewer bowls sell")
    ap.add_argument("--no-retrain", action="store_true")
    a = ap.parse_args()
    if a.demo:
        sales, log = ROOT / "data" / "demo_sales.csv", ROOT / "data" / "demo_forecast_log.csv"
        shutil.copy(ROOT / "data" / "sales.csv", sales)
        log.unlink(missing_ok=True)
        rng = np.random.default_rng(11)
        changed = None
        for k in range(a.demo):
            shift = -60 if a.world_changes_after and k >= a.world_changes_after else 0
            if shift and changed is None:
                changed = pd.read_csv(sales).date.iloc[-1]
            night(sales, log, rng=rng, shift=shift, retrain=False)
        valid_mae = json.loads((ROOT / "outputs" / "metrics.json").read_text())["mae"]
        plot_monitor(log, valid_mae, ROOT / "outputs" / "6_monitor.png",
                     changed=pd.Timestamp(changed) + pd.Timedelta(hours=12) if changed else None)
        print("saved outputs/6_monitor.png")
    else:
        night(ROOT / "data" / "sales.csv", ROOT / "data" / "forecast_log.csv", retrain=not a.no_retrain)
