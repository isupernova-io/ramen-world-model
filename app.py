"""Step 6, USE: the owner's dashboard.   Run:  streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.features import load
from src.simulate import load_model, simulate, summary, scenario_for, COLORS
from src.decide import profit_curve, choose, action_list, PRICE, COST
from src.explain import explain

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Ramen world model", page_icon="🍜", layout="wide")


@st.cache_resource
def model_and_data():
    model, params = load_model()
    return model, params, load()


@st.cache_data(show_spinner="Running 1,000 tomorrows through the model...")
def run(p_snow, p_close, bus_mean, price, cost):
    model, params, df = model_and_data()
    sc = scenario_for(df.iloc[-1]) | dict(p_snow=p_snow, p_close=p_close, bus_mean=bus_mean)
    futures, sc = simulate(model, params, df, scenario=sc)
    curve = profit_curve(futures.bowls, price=price, cost=cost)
    return futures, summary(futures, sc), curve


model, params, df = model_and_data()
today = df.iloc[-1]
base = scenario_for(today)

# ---- sidebar: what we believe about tomorrow ----
st.sidebar.header("Tomorrow's scenario")
st.sidebar.caption("Tonight's news: **snow tomorrow**" if today.snow_news else "Tonight's news: no snow warning")
p_snow = st.sidebar.slider("Chance of snow", 0.0, 1.0, float(base["p_snow"]), 0.05)
p_close = st.sidebar.slider("Chance the road closes, if it snows", 0.0, 1.0, float(base["p_close"]), 0.05)
bus_mean = st.sidebar.slider("Tour buses expected", 0.0, 6.0, float(base["bus_mean"]), 0.5)
price = st.sidebar.number_input("Price per bowl ($)", 1.0, 30.0, PRICE, 0.5)
cost = st.sidebar.number_input("Cost per bowl ($)", 0.5, 20.0, COST, 0.5)

futures, sim, curve = run(p_snow, p_close, bus_mean, price, cost)
best = choose(curve)
middle = curve.iloc[(curve.prep - sim["p50"]).abs().argmin()]
acts = action_list(int(best.prep))
decision = dict(prep=int(best.prep), expected_profit=round(best.expected_profit),
                sold_out_chance=round(best.sold_out_chance, 2), leftover=round(best.leftover),
                if_prep_median=dict(prep=int(middle.prep), expected_profit=round(middle.expected_profit)),
                actions=acts)

# ---- header and headline numbers ----
st.title("🍜 Rest-stop ramen: how many bowls tomorrow?")
st.caption(f"Tomorrow is {pd.Timestamp(sim['date']):%A, %B %d, %Y}. Synthetic data (rules planted on purpose). "
           "Every future runs through the trained model.")
c = st.columns(4)
c[0].metric("Prepare", f"{decision['prep']} bowls")
c[1].metric("Most likely sales (P50)", f"{sim['p50']} bowls")
c[2].metric("Likely range (P10 to P90)", f"{sim['p10']} to {sim['p90']}")
c[3].metric("Chance of selling out", f"{decision['sold_out_chance']:.0%}")

# ---- the 1,000 futures and the profit curve ----
kind_color = alt.Color("kind:N", title=None, scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                       legend=alt.Legend(orient="top"))
left, right = st.columns(2)
with left:
    st.subheader("1,000 possible tomorrows")
    hist = alt.Chart(futures).mark_bar(binSpacing=1).encode(
        x=alt.X("bowls:Q", bin=alt.Bin(step=10), title="Bowls sold tomorrow"),
        y=alt.Y("count():Q", stack=True, title="Futures"), color=kind_color,
        tooltip=["kind:N", alt.Tooltip("count():Q", title="futures")])
    rules = alt.Chart(pd.DataFrame(dict(x=[sim["p10"], sim["p50"], sim["p90"]], label=["P10", "P50", "P90"]))
                      ).mark_rule(strokeDash=[4, 3], color="#191919").encode(x="x:Q", tooltip=["label", "x"])
    st.altair_chart(hist + rules, use_container_width=True)
with right:
    st.subheader("Expected profit for each prep amount")
    line = alt.Chart(curve).mark_line(color="#257de0", strokeWidth=2).encode(
        x=alt.X("prep:Q", title="Bowls prepared"), y=alt.Y("expected_profit:Q", title="Expected profit ($)",
                                                          scale=alt.Scale(zero=False)),
        tooltip=["prep", alt.Tooltip("expected_profit:Q", format="$,.0f"),
                 alt.Tooltip("sold_out_chance:Q", format=".0%")])
    dot = alt.Chart(pd.DataFrame([best])).mark_point(size=160, filled=True, color="#f47230").encode(
        x="prep:Q", y="expected_profit:Q")
    st.altair_chart(line + dot, use_container_width=True)

# ---- the plan and the explanation ----
left, right = st.columns([1, 2])
with left:
    st.subheader("Tomorrow's prep list")
    st.dataframe(pd.DataFrame(acts.items(), columns=["Item", "Amount"]), hide_index=True, use_container_width=True)
with right:
    st.subheader("Explain for the owner")
    if st.button("Explain with Gemini", type="primary"):
        with st.spinner("Asking Gemini..."):
            text, source = explain(sim, decision)
        st.session_state["explain"] = (text, source)
    if "explain" in st.session_state:
        text, source = st.session_state["explain"]
        st.info(text)
        st.caption(f"Written by {source}. The numbers come from the world model." if source != "template"
                   else "No Gemini key found, so this is a fixed sentence. Add GEMINI_API_KEY to .env.")

# ---- how good is the model? ----
st.subheader("Last 60 days: forecast one day ahead vs actual")
bt_path = ROOT / "outputs" / "backtest.csv"
if bt_path.exists():
    bt = pd.read_csv(bt_path, parse_dates=["date"])
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
    band = alt.Chart(bt).mark_area(opacity=0.18, color="#257de0").encode(x=alt.X("date:T", title=None),
                                                                        y=alt.Y("p10:Q", title="Bowls", scale=alt.Scale(zero=False)), y2="p90:Q")
    f = alt.Chart(bt).mark_line(color="#257de0").encode(x="date:T", y="p50:Q")
    a = alt.Chart(bt).mark_line(color="#f47230", point=alt.OverlayMarkDef(color="#f47230")).encode(
        x="date:T", y="bowls:Q", tooltip=[alt.Tooltip("date:T"), "bowls", alt.Tooltip("p50:Q", format=".0f")])
    st.altair_chart(band + f + a, use_container_width=True)
    st.caption(f"Blue: model forecast and its P10 to P90 range. Orange: actual. Average error {m['mae']} bowls "
               f"(using last week's sales as the guess: {m['naive_last_week_mae']}).")
