"""Step 6, Use: the nightly run.

Every night, for each new day of sales:
  1. Forecast that day with the current model, given what really happened (snow, road, buses),
     using only the days before it, the same one-day-ahead forecast the validation error measures.
  2. Add the day to the sales log and log forecast vs. actual.
  3. Drift alarm: warn when the forecast keeps missing in the same direction, i.e. when the 7-day
     average of (forecast - actual) is more than twice the validation error (metrics.json, val_mae).
  4. Retrain once a week (when the model is 7+ days behind the log).
  5. Plan tomorrow: 1,000 futures from tonight's news, best prep, prep and staff list.

Real use (reads new days from data/inbox.csv, same columns as sales.csv; holiday optional):
  .venv\\Scripts\\python.exe scripts\\nightly.py
Or one day by hand:
  .venv\\Scripts\\python.exe scripts\\nightly.py --bowls 241 --snow 0 --road-closed 0 --buses 2 --snow-news 1
Demo (made-up weeks where a new highway exit opens halfway; never touches the real files):
  .venv\\Scripts\\python.exe scripts\\nightly.py --demo

Exit code: 0 = fine, 2 = drift alarm raised tonight (Task Scheduler shows it as "Last Run Result 0x2").
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
for name in ("lightning.pytorch", "lightning.fabric", "pytorch_lightning"):
    logging.getLogger(name).setLevel(logging.ERROR)

from decide import decide, plan_markdown  # noqa: E402
from features import build_features, is_holiday, load_sales  # noqa: E402
from observe import measure  # noqa: E402
from simulate import draw_from_range, model_range, simulate, summarize  # noqa: E402
from train import MODEL_PATH, PARAMS_PATH, QUANTILES, train_and_validate  # noqa: E402

COLUMNS = ["date", "bowls", "holiday", "snow_news", "snow", "road_closed", "buses"]
RETRAIN_EVERY_DAYS = 7
ALARM_WINDOW = 7
ALARM_FACTOR = 2.0
I10, I50, I90 = QUANTILES.index(0.1), QUANTILES.index(0.5), QUANTILES.index(0.9)


@dataclass
class Paths:
    sales: Path
    log: Path
    out: Path      # model, metrics, plan and nightly.log live here
    inbox: Path | None = None


REAL = Paths(sales=ROOT / "data" / "sales.csv", log=ROOT / "data" / "forecast_log.csv", out=ROOT / "outputs",
             inbox=ROOT / "data" / "inbox.csv")
DEMO = Paths(sales=ROOT / "data" / "demo_sales.csv", log=ROOT / "data" / "demo_forecast_log.csv",
             out=ROOT / "outputs" / "demo")


# --- Small helpers --------------------------------------------------------------------------
def say(paths: Paths, msg: str) -> None:
    print(msg, flush=True)
    paths.out.mkdir(parents=True, exist_ok=True)
    with open(paths.out / "nightly.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} {msg}\n")


def write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    os.replace(tmp, path)


def read_metrics(paths: Paths) -> dict:
    m = json.loads((paths.out / "metrics.json").read_text())
    m.setdefault("trained_through", m["val_end"])
    return m


def clean_day(day: dict) -> dict:
    d = {k: day.get(k) for k in COLUMNS}
    d["date"] = pd.Timestamp(d["date"])
    if d["holiday"] is None or pd.isna(d["holiday"]):
        d["holiday"] = is_holiday(d["date"])
    for k in COLUMNS[1:]:
        d[k] = int(d[k])
    return d


# --- One night ------------------------------------------------------------------------------
def add_day(day: dict, paths: Paths) -> dict | None:
    """Forecast the day (given its real conditions), add it to the log, update the forecast log."""
    day = clean_day(day)
    sales = pd.read_csv(paths.sales, parse_dates=["date"])
    last = sales.date.max()
    if day["date"] <= last:
        return None  # already in the log
    if day["date"] != last + pd.Timedelta(days=1):
        raise ValueError(f"{day['date'].date()} is not the day after the log's last day ({last.date()})")

    q = model_range(sales, build_features(sales), day["snow"], day["road_closed"], day["buses"], paths.out)
    metrics = read_metrics(paths)
    plan_path = paths.out / "plan_tomorrow.json"
    planned = None
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        planned = plan["best_prep"] if plan.get("date") == day["date"].date().isoformat() else None

    write_csv_atomic(pd.concat([sales, pd.DataFrame([day])], ignore_index=True)[COLUMNS], paths.sales)

    row = {
        "date": day["date"].date().isoformat(), "actual": day["bowls"], "forecast": round(float(q[I50]), 1),
        "q10": round(float(q[I10]), 1), "q90": round(float(q[I90]), 1),
        "error": round(float(q[I50]) - day["bowls"], 1),
        "snow": day["snow"], "road_closed": day["road_closed"], "buses": day["buses"],
        "planned_prep": planned, "model_trained_through": metrics["trained_through"],
    }
    log = pd.read_csv(paths.log) if paths.log.exists() else pd.DataFrame()
    log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)

    recent = log.tail(ALARM_WINDOW)
    threshold = ALARM_FACTOR * metrics["val_mae"]
    avg = float(recent.error.mean()) if len(recent) >= ALARM_WINDOW else float("nan")
    alarm = bool(len(recent) >= ALARM_WINDOW and abs(avg) > threshold)
    log.loc[log.index[-1], ["avg7_error", "threshold", "alarm"]] = [round(avg, 1), round(threshold, 1), alarm]
    write_csv_atomic(log, paths.log)
    return {**row, "avg7_error": avg, "threshold": threshold, "alarm": alarm}


def maybe_retrain(paths: Paths, force: bool = False) -> dict | None:
    sales = load_sales(paths.sales)
    metrics = read_metrics(paths)
    behind = (sales.date.max() - pd.Timestamp(metrics["trained_through"])).days
    if not force and behind < RETRAIN_EVERY_DAYS:
        return None
    return train_and_validate(sales, out_dir=paths.out, progress=False)


def plan_tomorrow(paths: Paths) -> dict:
    sales = load_sales(paths.sales)
    obs = measure(sales)
    news = int(sales.snow_news.iloc[-1])
    p_snow = obs["p_snow_after_news"] if news else obs["p_snow_after_no_news"]
    fut = simulate(p_snow, obs["p_closed_given_snow"], obs["avg_buses"], sales=sales, model_dir=paths.out)
    d = decide(fut)
    d.pop("curve")
    date = (sales.date.max() + pd.Timedelta(days=1))
    plan = {"date": date.date().isoformat(), "snow_news_tonight": news, "p_snow": p_snow, **d,
            "futures": summarize(fut)}
    (paths.out / "plan_tomorrow.json").write_text(json.dumps(plan, indent=2))
    day = f"{date:%A, %B} {date.day}, {date.year}"
    (paths.out / "plan_tomorrow.md").write_text(plan_markdown(d, day), encoding="utf-8")
    fut.to_csv(paths.out / "futures.csv", index=False)
    return plan


def run_night(day: dict, paths: Paths, retrain: bool = True) -> dict | None:
    r = add_day(day, paths)
    if r is None:
        say(paths, f"{pd.Timestamp(day['date']).date()}: already in the log, skipped")
        return None
    msg = (f"{r['date']}: sold {r['actual']}, model said {r['forecast']:.0f} "
           f"(miss {r['error']:+.0f})")
    if not np.isnan(r["avg7_error"]):
        msg += f" | 7-day avg miss {r['avg7_error']:+.1f} (limit +/-{r['threshold']:.1f})"
    say(paths, msg)
    if r["alarm"]:
        way = ("too HIGH: selling less than the model expects" if r["avg7_error"] > 0
               else "too LOW: selling more than the model expects")
        say(paths, f"  !! DRIFT ALARM: for {ALARM_WINDOW} days the forecast has run {way}. "
                   f"Something changed. Check what, and consider retraining or adjusting the plan.")
    if retrain:
        m = maybe_retrain(paths)
        if m:
            say(paths, f"  Retrained through {m['trained_through']} in {m['train_minutes']} min: "
                       f"validation error {m['val_mae']:.1f} bowls")
    plan = plan_tomorrow(paths)
    say(paths, f"  Plan for {plan['date']}: prepare {plan['best_prep']} bowls "
               f"(news tonight: {'snow' if plan['snow_news_tonight'] else 'no snow'})")
    return r


# --- Real nightly run -----------------------------------------------------------------------
def run_real(args) -> int:
    if args.bowls is not None:
        sales = load_sales(REAL.sales)
        date = args.date or (sales.date.max() + pd.Timedelta(days=1)).date().isoformat()
        days = [{"date": date, "bowls": args.bowls, "holiday": args.holiday, "snow_news": args.snow_news,
                 "snow": args.snow, "road_closed": args.road_closed, "buses": args.buses}]
    elif REAL.inbox and REAL.inbox.exists():
        days = pd.read_csv(REAL.inbox).to_dict("records")
    else:
        say(REAL, f"Nothing new: no --bowls given and no {REAL.inbox.relative_to(ROOT)}")
        return 0
    alarm = False
    for day in sorted(days, key=lambda x: str(x["date"])):
        r = run_night(day, REAL, retrain=not args.no_retrain)
        alarm |= bool(r and r["alarm"])
    return 2 if alarm else 0


# --- Demo: a new highway exit opens halfway -------------------------------------------------
def make_demo_days(n_days: int, exit_day: int, drop: float, seed: int = 11) -> pd.DataFrame:
    """Made-up days after the real log. The 'world' before the exit is the trained model itself
    (one random draw from its range, with January-like weather); from exit_day on, sales drop by `drop`."""
    rng = np.random.default_rng(seed)
    world = load_sales(REAL.sales)
    obs = measure(world)
    winter = world[world.date.dt.month.isin([12, 1, 2])]
    p_news = float(winter.snow_news.mean())
    days = []
    for i in range(n_days):
        date = world.date.max() + pd.Timedelta(days=1)
        news_last_night = int(world.snow_news.iloc[-1])
        snow = int(rng.random() < (obs["p_snow_after_news"] if news_last_night else obs["p_snow_after_no_news"]))
        closed = int(snow and rng.random() < obs["p_closed_given_snow"])
        buses = int(rng.poisson(obs["avg_buses"]))
        q = model_range(world, build_features(world), snow, closed, buses, REAL.out)
        no_exit = int(round(float(draw_from_range(q, np.array([rng.random()]))[0])))
        row = {"date": date, "bowls": no_exit, "holiday": is_holiday(date), "snow_news": int(rng.random() < p_news),
               "snow": snow, "road_closed": closed, "buses": buses}
        world = pd.concat([world, pd.DataFrame([row])], ignore_index=True)
        actual = no_exit if i + 1 < exit_day else int(round(no_exit * (1 - drop)))
        days.append({**row, "bowls": actual, "bowls_without_exit": no_exit, "exit_open": int(i + 1 >= exit_day)})
    return pd.DataFrame(days)


def plot_demo(log: pd.DataFrame, exit_date: pd.Timestamp, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log = log.assign(date=pd.to_datetime(log.date))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, height_ratios=[1.3, 1])
    a1.fill_between(log.date, log.q10, log.q90, color="#9ecae1", alpha=0.45, lw=0, label="Model range (10-90%)")
    a1.plot(log.date, log.forecast, color="#2171b5", lw=2, label="Model forecast")
    a1.plot(log.date, log.actual, color="#222", marker="o", ms=4, lw=1.4, label="Actual (made up)")
    a1.set_ylabel("Bowls")
    a1.set_title("Demo: a new highway exit opens and the forecast starts missing")
    a1.legend(loc="lower left", fontsize=9, frameon=False, ncol=3)

    thr = log.threshold.iloc[-1]
    a2.bar(log.date, log.error, color=np.where(log.error > 0, "#fdae6b", "#9ecae1"), width=0.8,
           label="Daily miss (forecast - actual)")
    a2.plot(log.date, log.avg7_error, color="#222", lw=2, marker="o", ms=3, label="7-day average miss")
    a2.step(log.date, log.threshold, where="mid", color="#d62728", ls="--", lw=1.2, label="Alarm limit (2× validation error)")
    a2.step(log.date, -log.threshold, where="mid", color="#d62728", ls="--", lw=1.2)
    a2.axhline(0, color="#999", lw=0.8)
    alarms = log[log.alarm == True]  # noqa: E712
    a2.scatter(alarms.date, alarms.avg7_error, color="#d62728", s=70, zorder=5, label="Alarm")
    a2.set_ylabel("Bowls")
    a2.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
    for ax in (a1, a2):
        ax.axvline(exit_date - pd.Timedelta(hours=12), color="#555", ls=":", lw=1.2)
        ax.grid(alpha=0.3)
    a1.text(exit_date, a1.get_ylim()[1], "  new exit opens", va="top", fontsize=9, color="#555")
    if not np.isnan(thr):
        a2.set_ylim(min(-thr * 1.6, log.error.min() * 1.1), max(thr * 1.6, log.error.max() * 1.1))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_demo(args) -> int:
    print(f"Demo: {args.days} made-up days after the real log; a new highway exit opens on day {args.exit_day} "
          f"and takes {args.drop:.0%} of the customers. Real files are not touched.\n")
    DEMO.out.mkdir(parents=True, exist_ok=True)
    for f in (DEMO.log, DEMO.out / "nightly.log", DEMO.out / "plan_tomorrow.json"):
        f.unlink(missing_ok=True)
    shutil.copy(REAL.sales, DEMO.sales)
    for name in (MODEL_PATH.name, PARAMS_PATH.name, "metrics.json"):
        shutil.copy(REAL.out / name, DEMO.out / name)

    days = make_demo_days(args.days, args.exit_day, args.drop)
    days.to_csv(DEMO.out / "demo_days.csv", index=False, date_format="%Y-%m-%d")
    exit_date = days.date[days.exit_open == 1].min()

    for day in days.to_dict("records"):
        run_night(day, DEMO, retrain=not args.no_retrain)

    log = pd.read_csv(DEMO.log)
    plot_demo(log, exit_date, DEMO.out / "drift_demo.png")
    alarms = log[log.alarm == True]  # noqa: E712
    print()
    if len(alarms):
        first = alarms.iloc[0]
        lag = (pd.Timestamp(first.date) - exit_date).days
        print(f"First alarm: {first.date}, {lag} days after the exit opened on {exit_date.date()} "
              f"(7-day average miss {first.avg7_error:+.1f}, limit +/-{first.threshold:.1f}).")
    else:
        print("No alarm was raised.")
    print(f"Saved {DEMO.out.relative_to(ROOT)}/drift_demo.png and the demo log {DEMO.log.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="run the new-highway-exit demo")
    ap.add_argument("--days", type=int, default=28, help="demo: number of made-up days")
    ap.add_argument("--exit-day", type=int, default=15, help="demo: the day the new exit opens")
    ap.add_argument("--drop", type=float, default=0.25, help="demo: share of customers the exit takes away")
    ap.add_argument("--no-retrain", action="store_true", help="skip the weekly retrain")
    ap.add_argument("--date")
    ap.add_argument("--bowls", type=int)
    ap.add_argument("--snow", type=int, default=0)
    ap.add_argument("--road-closed", type=int, default=0)
    ap.add_argument("--buses", type=int, default=0)
    ap.add_argument("--snow-news", type=int, default=0, help="1 if tonight's news says snow tomorrow")
    ap.add_argument("--holiday", type=int, help="default: from the holiday rule")
    args = ap.parse_args()
    return run_demo(args) if args.demo else run_real(args)


if __name__ == "__main__":
    sys.exit(main())
