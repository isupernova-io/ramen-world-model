"""Human check: did the model learn the rules we planted? (needs a trained model: python src/train.py)"""
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import load
from src.simulate import load_model, simulate

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "tft.ckpt").exists(), reason="train the model first")


@pytest.fixture(scope="module")
def ctx():
    df = load()
    model, params = load_model()
    return df, model, params


def tomorrow_p50(ctx, snow, closed, buses=1.5):
    df, model, params = ctx
    sc = dict(date=df.date.iloc[-1] + pd.Timedelta(days=1), p_snow=snow, p_close=closed, bus_mean=buses)
    futures, _ = simulate(model, params, df, n=50, seed=1, scenario=sc)
    return futures.p50.mean()


def test_road_closure_raises_the_forecast(ctx):
    assert tomorrow_p50(ctx, snow=1, closed=1) > tomorrow_p50(ctx, snow=0, closed=0) + 30


def test_snow_with_open_road_lowers_the_forecast(ctx):
    assert tomorrow_p50(ctx, snow=1, closed=0) < tomorrow_p50(ctx, snow=0, closed=0) - 15


def test_more_buses_raise_the_forecast(ctx):
    assert tomorrow_p50(ctx, snow=0, closed=0, buses=5) > tomorrow_p50(ctx, snow=0, closed=0, buses=0) + 30
