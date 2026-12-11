"""Steps 4 and 5, Choose and Action: pick tomorrow's prep and turn it into a prep and staff list.

Economics: a bowl sells for $9 and costs $3 to prepare; leftovers are thrown away.
  profit(prep, demand) = price * min(prep, demand) - cost * prep
For every prep amount from 150 to 360 we average the profit over the 1,000 simulated futures
(outputs/futures.csv, from src/simulate.py) and pick the best.

Sanity check (the newsvendor rule): the best prep sits near the (price - cost) / price = 67th percentile
of the futures. An unsold bowl loses $3, a bowl we could have sold loses $6 of profit, so it pays to
prepare a bit more than the middle of the range.

Run:  .venv\\Scripts\\python.exe src\\decide.py

Saves to outputs/:
  profit_curve.png    expected profit for each prep amount
  plan_tomorrow.json  the decision, prep list and staff list
  plan_tomorrow.md    the same, printable for the kitchen
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["text.parse_math"] = False  # "$9" is money, not math
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

PRICE = 9.0
COST = 3.0
PREP_MIN, PREP_MAX = 150, 360

# --- Kitchen assumptions: NOT from the sales log. Edit these to match your own recipe and crew. ---
PER_BOWL = {  # item: (amount per bowl, unit, how it's bought/prepared)
    "Noodles": (0.15, "kg", None),
    "Broth": (0.45, "L", None),
    "Chashu pork": (0.08, "kg", None),
    "Soft-boiled eggs": (1, "eggs", None),
    "Nori sheets": (2, "sheets", None),
    "Scallions": (0.015, "kg", None),
}
BOWLS_PER_COOK = 80        # bowls one cook can handle in a day
BOWLS_PER_FRONT = 120      # bowls one counter/cashier person can handle in a day
MIN_COOKS, MIN_FRONT = 2, 1


# --- Choose ---------------------------------------------------------------------------------
def profit(prep: np.ndarray | int, demand: np.ndarray, price: float = PRICE, cost: float = COST) -> np.ndarray:
    prep = np.asarray(prep)[..., None]
    return price * np.minimum(prep, demand) - cost * prep


def profit_curve(demand: np.ndarray, price: float = PRICE, cost: float = COST,
                 prep_min: int = PREP_MIN, prep_max: int = PREP_MAX) -> pd.DataFrame:
    """Expected profit, sales, leftovers and sell-out chance for every prep amount."""
    demand = np.asarray(demand, dtype=float)
    preps = np.arange(prep_min, prep_max + 1)
    p = profit(preps, demand, price, cost)
    sold = np.minimum(preps[:, None], demand)
    return pd.DataFrame({
        "prep": preps,
        "expected_profit": p.mean(axis=1),
        "profit_p10": np.percentile(p, 10, axis=1),
        "expected_sold": sold.mean(axis=1),
        "expected_leftover": (preps[:, None] - sold).mean(axis=1),
        "expected_turned_away": (demand - sold).mean(axis=1),
        "p_sell_out": (demand[None, :] >= preps[:, None]).mean(axis=1),
    })


def best_prep(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve.expected_profit.idxmax()]


# --- Act ------------------------------------------------------------------------------------
def _fmt(x: float, unit: str) -> str:
    return f"{x:,.0f} {unit}" if unit in ("eggs", "sheets") or x >= 100 else f"{x:,.1f} {unit}"


def prep_list(bowls: int) -> list[dict]:
    rows = []
    for item, (per, unit, _) in PER_BOWL.items():
        total = per * bowls
        if unit in ("eggs", "sheets"):
            total = math.ceil(total)
        rows.append({"item": item, "per_bowl": per, "unit": unit, "total": round(total, 2), "text": _fmt(total, unit)})
    return rows


def staff_list(bowls: int) -> dict:
    cooks = max(MIN_COOKS, math.ceil(bowls / BOWLS_PER_COOK))
    front = max(MIN_FRONT, math.ceil(bowls / BOWLS_PER_FRONT))
    return {"cooks": cooks, "front": front, "total": cooks + front}


def decide(fut: pd.DataFrame, price: float = PRICE, cost: float = COST) -> dict:
    """The full decision from a futures table (needs columns bowls and kind)."""
    demand = fut.bowls.to_numpy()
    curve = profit_curve(demand, price, cost)
    best = best_prep(curve)
    q = int(best.prep)
    ratio = (price - cost) / price

    def at(prep: int) -> dict:
        r = curve.loc[curve.prep == int(np.clip(prep, PREP_MIN, PREP_MAX))].iloc[0]
        return {"prep": int(r.prep), "expected_profit": round(float(r.expected_profit), 2),
                "p_sell_out": round(float(r.p_sell_out), 3)}

    by_kind = {}
    for kind, part in fut.groupby("kind"):
        kb = best_prep(profit_curve(part.bowls.to_numpy(), price, cost))
        by_kind[kind] = {"share": round(len(part) / len(fut), 3), "best_prep_if_known": int(kb.prep)}

    return {
        "price": price,
        "cost": cost,
        "best_prep": q,
        "expected_profit": round(float(best.expected_profit), 2),
        "profit_bad_day_p10": round(float(best.profit_p10), 2),
        "expected_sold": round(float(best.expected_sold), 1),
        "expected_leftover": round(float(best.expected_leftover), 1),
        "expected_turned_away": round(float(best.expected_turned_away), 1),
        "p_sell_out": round(float(best.p_sell_out), 3),
        "critical_ratio": round(ratio, 3),
        "newsvendor_check": int(round(np.quantile(demand, ratio))),
        "compare": {
            "prep_average_demand": at(round(demand.mean())),
            "prep_median_demand": at(round(np.median(demand))),
        },
        "if_you_knew_the_weather": by_kind,
        "prep_list": prep_list(q),
        "staff": staff_list(q),
        "curve": curve,
    }


# --- Report ---------------------------------------------------------------------------------
def plot_profit_curve(curve: pd.DataFrame, d: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(curve.prep, curve.expected_profit, color="#2171b5", lw=2.2, label="Expected profit")
    ax.fill_between(curve.prep, curve.profit_p10, curve.expected_profit, color="#9ecae1", alpha=0.35, lw=0,
                    label="Down to a bad day (10th percentile)")
    q, p = d["best_prep"], d["expected_profit"]
    ax.axvline(q, color="#08519c", ls="--", lw=1)
    ax.scatter([q], [p], color="#08519c", s=80, zorder=5)
    ax.annotate(f"Prep {q} bowls\n${p:,.0f} expected", (q, p), xytext=(12, -38), textcoords="offset points",
                fontsize=10, color="#08519c", fontweight="bold")
    avg = d["compare"]["prep_average_demand"]
    ax.scatter([avg["prep"]], [avg["expected_profit"]], color="#999", s=40, zorder=5)
    ax.annotate(f"Average demand ({avg['prep']}): ${avg['expected_profit']:,.0f}", (avg["prep"], avg["expected_profit"]),
                xytext=(-10, -30), textcoords="offset points", fontsize=9, color="#555", ha="right")
    ax.set_xlabel("Bowls prepared")
    ax.set_ylabel("Profit for the day ($)")
    ax.set_title(f"Expected profit over 1,000 futures (sell ${d['price']:.0f}, cost ${d['cost']:.0f}, leftovers wasted)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plan_markdown(d: dict, day: str) -> str:
    lines = [
        f"# Prep plan for {day}",
        "",
        f"**Prepare {d['best_prep']} bowls.**  Expected profit ${d['expected_profit']:,.0f}"
        f" (a bad day, 1 in 10: ${d['profit_bad_day_p10']:,.0f}).",
        "",
        f"- Expected to sell {d['expected_sold']:.0f}, throw away {d['expected_leftover']:.0f},"
        f" turn away {d['expected_turned_away']:.0f}",
        f"- Chance of selling out: {d['p_sell_out']:.0%}",
        "",
        "## Prep list",
        "",
        "| Item | Per bowl | Total |",
        "|---|---|---|",
    ]
    def per(r):
        unit = r["unit"].rstrip("s") if r["per_bowl"] == 1 else r["unit"]
        return f"{r['per_bowl']:g} {unit}"

    lines += [f"| {r['item']} | {per(r)} | {r['text']} |" for r in d["prep_list"]]
    s = d["staff"]
    lines += [
        "",
        "## Staff",
        "",
        f"- Cooks: {s['cooks']}",
        f"- Counter: {s['front']}",
        f"- Total: {s['total']}",
        "",
        "## If you knew the weather",
        "",
    ]
    for kind, v in d["if_you_knew_the_weather"].items():
        lines.append(f"- {kind} ({v['share']:.0%} of futures): best prep {v['best_prep_if_known']}")
    lines += ["", "_Recipe amounts and staffing rates are editable assumptions in src/decide.py._", ""]
    return "\n".join(lines)


def main() -> None:
    path = OUT / "futures.csv"
    if not path.exists():
        sys.exit("No futures yet: run src/simulate.py first.")
    fut = pd.read_csv(path)
    summary = json.loads((OUT / "futures_summary.json").read_text())
    day = pd.Timestamp(summary["tomorrow"]["date"]).strftime("%A, %B %d, %Y").replace(" 0", " ")

    d = decide(fut)
    curve = d.pop("curve")
    plot_profit_curve(curve, {**d, "curve": curve}, OUT / "profit_curve.png")
    (OUT / "plan_tomorrow.json").write_text(json.dumps({"date": summary["tomorrow"]["date"], **d}, indent=2))
    md = plan_markdown(d, day)
    (OUT / "plan_tomorrow.md").write_text(md, encoding="utf-8")

    avg = d["compare"]["prep_average_demand"]
    print(f"Best prep: {d['best_prep']} bowls -> expected profit ${d['expected_profit']:,.2f}")
    print(f"  Newsvendor check: {d['critical_ratio']:.0%} percentile of the futures = {d['newsvendor_check']} bowls")
    print(f"  Preparing the average demand ({avg['prep']}) would make ${avg['expected_profit']:,.2f}")
    print()
    print(md)


if __name__ == "__main__":
    main()
