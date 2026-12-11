"""Step 6, Use: the dashboard.

Run:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from decide import PREP_MAX, PREP_MIN, decide  # noqa: E402
from explain import explain, has_key  # noqa: E402
from features import load_sales  # noqa: E402
from simulate import KIND_COLORS, KINDS, measured_chances, simulate, summarize, tomorrow_chances  # noqa: E402

OUT = ROOT / "outputs"
MODEL = OUT / "tft.ckpt"

st.set_page_config(page_title="Ramen: bowls tomorrow", page_icon="🍜", layout="wide")


# --- Data -----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def base():
    sales = load_sales()
    ch = tomorrow_chances(sales, measured_chances(sales))
    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
    val_path = OUT / "validation.csv"
    val = pd.read_csv(val_path, parse_dates=["date"]) if val_path.exists() else None
    return sales, ch, metrics, val


@st.cache_data(show_spinner="Running 1,000 futures through the model...")
def futures(p_snow: float, p_closed: float, mean_buses: float) -> pd.DataFrame:
    return simulate(p_snow, p_closed, mean_buses, sales=load_sales())


if not MODEL.exists():
    st.error("No trained model yet. Run `.venv\\Scripts\\python.exe src\\train.py` first.")
    st.stop()

sales, ch, metrics, val = base()
tomorrow = pd.Timestamp(ch["date"])

# --- Sidebar: the scenario ------------------------------------------------------------------
with st.sidebar:
    st.header("Tomorrow's scenario")
    st.caption(f"Tonight's news: **{'snow tomorrow' if ch['snow_news_tonight'] else 'no snow'}**")
    p_snow = st.slider("Chance of snow", 0.0, 1.0, round(ch["p_snow"], 2), 0.01,
                       help="Default: how often it snowed after an evening like tonight, in the sales log.")
    p_closed = st.slider("Chance the road closes, if it snows", 0.0, 1.0, round(ch["p_closed_given_snow"], 2), 0.01,
                         help="Default: how often the Thruway closed on a snow day, in the sales log.")
    mean_buses = st.slider("Tour buses expected", 0.0, 6.0, round(ch["mean_buses"], 1), 0.1,
                           help="Average of a Poisson draw. Default: the log's average per day.")
    price = st.number_input("Price per bowl ($)", 1.0, 50.0, 9.0, 0.5)
    cost = st.number_input("Cost per bowl ($)", 0.0, 49.0, 3.0, 0.5)
    if cost >= price:
        st.warning("Cost is at or above price: every bowl loses money.")

fut = futures(p_snow, p_closed, mean_buses)
d = decide(fut, price=price, cost=cost)
curve = d.pop("curve")
summary = summarize(fut)
scenario = {"snow_news_tonight": ch["snow_news_tonight"], "p_snow": p_snow, "p_closed": p_closed,
            "mean_buses": mean_buses}

# --- Header and the answer ------------------------------------------------------------------
st.title("🍜 Rest-stop ramen: how many bowls tomorrow?")
st.caption(f"Tomorrow is {tomorrow.strftime('%A, %B')} {tomorrow.day}, {tomorrow.year}. "
           "Fictional shop, synthetic data. Every future runs through the trained model.")

pct = summary["percentiles"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Prepare", f"{d['best_prep']} bowls")
c2.metric("Expected profit", f"${d['expected_profit']:,.0f}")
c3.metric("Most likely sales (P50)", f"{pct['p50']} bowls")
c4.metric("Likely range (P5 to P95)", f"{pct['p05']} to {pct['p95']}")
c5.metric("Chance of selling out", f"{d['p_sell_out']:.0%}")
if d["best_prep"] in (PREP_MIN, PREP_MAX):
    st.warning(f"The best prep is at the edge of the range searched ({PREP_MIN} to {PREP_MAX}).")

# --- Futures and profit curve ---------------------------------------------------------------
left, right = st.columns(2)
color = alt.Color("kind:N", title=None, scale=alt.Scale(domain=KINDS, range=[KIND_COLORS[k] for k in KINDS]),
                  legend=alt.Legend(orient="top"))

with left:
    st.subheader("1,000 possible tomorrows")
    hist = (
        alt.Chart(fut)
        .mark_bar()
        .encode(
            x=alt.X("bowls:Q", bin=alt.Bin(step=5), title="Bowls sold tomorrow"),
            y=alt.Y("count():Q", stack=True, title="Futures"),
            color=color,
            order=alt.Order("kind_order:Q"),
            tooltip=["kind:N", alt.Tooltip("count():Q", title="futures")],
        )
        .transform_calculate(kind_order=f"indexof({json.dumps(KINDS)}, datum.kind)")
    )
    prep_rule = alt.Chart(pd.DataFrame({"x": [d["best_prep"]]})).mark_rule(color="#08519c", strokeDash=[5, 3]).encode(
        x="x:Q")
    st.altair_chart((hist + prep_rule).properties(height=330), width="stretch")
    by = summary["by_kind"]
    st.caption(" · ".join(f"{k}: {v['futures']} futures, avg {v['mean_bowls']:.0f}" for k, v in by.items()
                          if v["futures"]) + f" · dashed line: prep {d['best_prep']}")

with right:
    st.subheader("Expected profit for each prep amount")
    line = alt.Chart(curve).mark_line(color="#2171b5", strokeWidth=2.5).encode(
        x=alt.X("prep:Q", title="Bowls prepared", scale=alt.Scale(domain=[PREP_MIN, PREP_MAX])),
        y=alt.Y("expected_profit:Q", title="Expected profit ($)", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("prep:Q", title="prep"), alt.Tooltip("expected_profit:Q", title="profit $", format=",.0f"),
                 alt.Tooltip("p_sell_out:Q", title="sell-out chance", format=".0%"),
                 alt.Tooltip("expected_leftover:Q", title="leftovers", format=".0f")],
    )
    best = alt.Chart(pd.DataFrame({"prep": [d["best_prep"]], "expected_profit": [d["expected_profit"]]})).mark_point(
        color="#e6550d", size=120, filled=True).encode(x="prep:Q", y="expected_profit:Q")
    st.altair_chart((line + best).properties(height=360), width="stretch")
    st.caption(f"Best: {d['best_prep']} bowls. Expected to sell {d['expected_sold']:.0f}, "
               f"throw away {d['expected_leftover']:.0f}, turn away {d['expected_turned_away']:.0f}.")

# --- Prep list and explanation --------------------------------------------------------------
left, right = st.columns([1, 1.4])
with left:
    st.subheader("Tomorrow's prep list")
    rows = [{"Item": r["item"], "Amount": r["text"]} for r in d["prep_list"]]
    s = d["staff"]
    rows += [{"Item": "Cooks on shift", "Amount": str(s["cooks"])},
             {"Item": "Counter staff", "Amount": str(s["front"])}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Recipe amounts and staffing rates are assumptions in src/decide.py.")

with right:
    st.subheader("Explain for the owner")
    key = (p_snow, p_closed, mean_buses, price, cost)
    if st.session_state.get("explained_for") != key:
        st.session_state.pop("explanation", None)
    if st.button("Explain with Gemini", type="primary"):
        with st.spinner("Asking Gemini..." if has_key() else "No key found..."):
            st.session_state["explanation"] = explain(d, scenario, summary, metrics)
            st.session_state["explained_for"] = key
    if "explanation" in st.session_state:
        e = st.session_state["explanation"]
        st.info(e.text)
        st.caption(e.source)
    elif not has_key():
        st.caption("No GEMINI_API_KEY in .env: the button will show a fixed sentence with the numbers.")

    st.markdown("**If you knew the weather**")
    st.dataframe(pd.DataFrame([{"Kind of day": k, "Share of futures": f"{v['share']:.0%}",
                                "Best prep": v["best_prep_if_known"]}
                               for k, v in d["if_you_knew_the_weather"].items()]),
                 hide_index=True, width="stretch")

# --- Last 60 days ---------------------------------------------------------------------------
st.subheader("Last 60 days: forecast vs. actual")
if val is None:
    st.info("Run src/train.py to see the validation chart.")
else:
    band = alt.Chart(val).mark_area(opacity=0.3, color="#9ecae1").encode(
        x=alt.X("date:T", title=None), y=alt.Y("q10:Q", title="Bowls", scale=alt.Scale(zero=False)), y2="q90:Q")
    long = val.melt(id_vars=["date"], value_vars=["actual", "forecast", "baseline"], var_name="series",
                    value_name="bowls")
    long["series"] = long["series"].map({"actual": "Actual", "forecast": "Model forecast",
                                         "baseline": "Same as last week"})
    lines = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=20)).encode(
        x="date:T", y="bowls:Q",
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Actual", "Model forecast", "Same as last week"],
                                        range=["#222222", "#2171b5", "#bbbbbb"])),
        strokeDash=alt.condition(alt.datum.series == "Same as last week", alt.value([4, 3]), alt.value([1, 0])),
        tooltip=[alt.Tooltip("date:T"), "series:N", alt.Tooltip("bowls:Q", format=".0f")],
    )
    events = val[val.snow == 1].assign(kind=lambda x: x.road_closed.map({0: "Snow, road open", 1: "Snow, road closed"}))
    marks = alt.Chart(events).mark_point(shape="triangle-down", size=90, filled=True).encode(
        x="date:T", y="actual:Q",
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=KINDS[1:], range=[KIND_COLORS[k] for k in KINDS[1:]]),
                        legend=alt.Legend(orient="top")),
    )
    st.altair_chart(alt.layer(band, lines, marks).resolve_scale(color="independent").properties(height=320),
                    width="stretch")
    if metrics:
        st.caption(f"One day ahead, {metrics['val_start']} to {metrics['val_end']}: model average error "
                   f"{metrics['val_mae']:.1f} bowls vs. {metrics['baseline_mae']:.1f} for last week's sales. "
                   "Shaded: the model's 10–90% range.")
