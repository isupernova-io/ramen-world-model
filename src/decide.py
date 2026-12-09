"""Steps 4 and 5, CHOOSE and ACTION: pick the prep amount, then turn it into tomorrow's list.

A bowl sells for $9 and costs $3 to prepare; unsold bowls are thrown away.
For every prep amount we average the profit over the 1,000 futures and keep the best.
Run:  python src/decide.py
"""
from pathlib import Path
import json, math, sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRICE, COST = 9.0, 3.0
PLANS = np.arange(150, 361, 5)
PER_BOWL = {"Noodle packs": 1, "Broth (liters)": 0.45, "Eggs": 1, "Green onion (kg)": 0.02}
BOWLS_PER_COOK = 60


def profit_curve(demand, plans=PLANS, price=PRICE, cost=COST):
    d = np.asarray(demand)[:, None]
    profit = price * np.minimum(d, plans) - cost * plans
    return pd.DataFrame(dict(prep=plans, expected_profit=profit.mean(axis=0),
                             sold_out_chance=(d > plans).mean(axis=0),
                             leftover=np.maximum(plans - d, 0).mean(axis=0)))


def choose(curve):
    return curve.loc[curve.expected_profit.idxmax()]


def action_list(bowls):
    items = [(name, round(bowls * per, 1) if per < 1 else int(bowls * per)) for name, per in PER_BOWL.items()]
    items.append(("Cooks on shift", max(2, math.ceil(bowls / BOWLS_PER_COOK))))
    return dict(items)


def plot_curve(curve, best, path):
    from src.style import plt, BLUE, ORANGE, note
    fig, ax = plt.subplots()
    ax.plot(curve.prep, curve.expected_profit, color=BLUE)
    ax.scatter([best.prep], [best.expected_profit], s=90, color=ORANGE, edgecolor="white", lw=2, zorder=3)
    ax.annotate(f"Best: {int(best.prep)} bowls\n${best.expected_profit:,.0f} expected, "
                f"sold out {best.sold_out_chance:.0%} of futures",
                (best.prep, best.expected_profit), xytext=(12, -40), textcoords="offset points", fontsize=11,
                parse_math=False)
    ax.set_title("Expected profit for each prep amount (average of 1,000 futures)")
    ax.set_xlabel("Bowls prepared")
    ax.set_ylabel("Expected profit ($)", parse_math=False)
    note(ax, f"Synthetic data. A bowl sells for ${PRICE:.0f} and costs ${COST:.0f}; leftovers are thrown away.")
    fig.savefig(path)


if __name__ == "__main__":
    futures = pd.read_csv(ROOT / "outputs" / "futures.csv")
    curve = profit_curve(futures.bowls)
    best = choose(curve)
    acts = action_list(int(best.prep))
    curve.to_csv(ROOT / "outputs" / "profit_curve.csv", index=False)
    plot_curve(curve, best, ROOT / "outputs" / "5_profit.png")
    median = curve.iloc[(curve.prep - futures.bowls.median()).abs().argmin()]
    decision = dict(prep=int(best.prep), expected_profit=round(best.expected_profit),
                    sold_out_chance=round(best.sold_out_chance, 2), leftover=round(best.leftover),
                    if_prep_median=dict(prep=int(median.prep), expected_profit=round(median.expected_profit)),
                    actions=acts)
    (ROOT / "outputs" / "decision.json").write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2))
    print("saved outputs/decision.json, outputs/profit_curve.csv, outputs/5_profit.png")
