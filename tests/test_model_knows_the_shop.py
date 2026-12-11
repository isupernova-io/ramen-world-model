"""Step 3c: check that the trained model learned what the owner knows about the shop.

With everything else fixed (same day, same history, same news, same buses):
  - a road closure raises the forecast,
  - snow with the road open lowers it,
  - more buses raise it.

The checks run the trained model (outputs/tft.ckpt) on several winter days from the log, not only
tomorrow, and compare its median forecast. Train first:  .venv\\Scripts\\python.exe src\\train.py
Run:  .venv\\Scripts\\python.exe -m pytest -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import build_features, load_sales  # noqa: E402
from train import MODEL_PATH, QUANTILES  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="no trained model: run src/train.py first")

MEDIAN = QUANTILES.index(0.5)

# Forecast the day after each of these dates, using only the log up to that date.
# Winter days, different weekdays, with and without snow news, and the real "tomorrow" (New Year's Day).
CUTOFFS = ["2026-12-31", "2026-12-08", "2026-02-10", "2025-01-20", "2024-12-14"]
BUS_COUNTS = [0, 2, 4, 6]


@pytest.fixture(scope="module", params=CUTOFFS)
def day(request):
    """Returns a function: scenario -> the model's median forecast for the day after the cutoff."""
    from simulate import model_range

    sales = load_sales()
    sales = sales[sales.date <= pd.Timestamp(request.param)].reset_index(drop=True)
    feats = build_features(sales)

    def forecast(snow: int, road_closed: int, buses: int) -> float:
        return float(model_range(sales, feats, snow, road_closed, buses)[MEDIAN])

    forecast.label = (pd.Timestamp(request.param) + pd.Timedelta(days=1)).strftime("%a %Y-%m-%d")
    return forecast


@pytest.mark.parametrize("buses", [0, 2, 5])
def test_road_closure_raises_forecast(day, buses):
    open_road = day(snow=1, road_closed=0, buses=buses)
    closed = day(snow=1, road_closed=1, buses=buses)
    no_snow = day(snow=0, road_closed=0, buses=buses)
    assert closed > open_road, f"{day.label}: closed {closed:.0f} not above snow+open {open_road:.0f}"
    assert closed > no_snow, f"{day.label}: closed {closed:.0f} not above no snow {no_snow:.0f}"


@pytest.mark.parametrize("buses", [0, 2, 5])
def test_snow_with_road_open_lowers_forecast(day, buses):
    no_snow = day(snow=0, road_closed=0, buses=buses)
    snow_open = day(snow=1, road_closed=0, buses=buses)
    assert snow_open < no_snow, f"{day.label}: snow+open {snow_open:.0f} not below no snow {no_snow:.0f}"


@pytest.mark.parametrize("snow,road_closed", [(0, 0), (1, 0), (1, 1)], ids=["no-snow", "snow-open", "snow-closed"])
def test_more_buses_raise_forecast(day, snow, road_closed):
    f = [day(snow=snow, road_closed=road_closed, buses=b) for b in BUS_COUNTS]
    steps = ", ".join(f"{b} buses: {v:.0f}" for b, v in zip(BUS_COUNTS, f))
    assert all(b > a for a, b in zip(f, f[1:])), f"{day.label}: forecast does not rise with buses ({steps})"
