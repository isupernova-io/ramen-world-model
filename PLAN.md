# Plan: a world model for a rest-stop ramen shop

**Question:** The news says snow is coming. How many bowls should the shop prepare for tomorrow?

Everything runs on one laptop, CPU only. The data is synthetic: three years of daily sales made from rules we
planted on purpose, so we can check that the model learns them.

## The six steps

| Step | What it does here | File |
|---|---|---|
| 1. Observation | Make three years of daily sales with planted rules | `data/generate.py` |
| 2. See | Turn raw days into features; mark which are known ahead | `src/features.py` |
| 3. Look ahead | Train a Temporal Fusion Transformer (TFT); validate day by day on the last 60 days | `src/train.py` |
| 3. Look ahead | Run 1,000 possible tomorrows through the trained model | `src/simulate.py` |
| 4. Choose | Pick the prep amount with the highest expected profit | `src/decide.py` |
| 5. Action | Turn it into tomorrow's prep and staff list | `src/decide.py` |
| 6. Use | Dashboard, Gemini explanation, nightly run and error alarm | `app.py`, `src/explain.py`, `scripts/nightly.py` |

Checks: `tests/` makes sure the model learned the planted rules (a road closure raises the forecast, snow without a
closure lowers it, a snow-news day raises it).

## Planted rules (step 1)

| Rule | Effect on bowls |
|---|---|
| Base day | 200 |
| Weekend | +40 |
| Holiday | +30 |
| Snow-forecast news that day | +25 (people travel early) |
| Snow, road open | −30 |
| Snow, road closed | +60 (stranded drivers) |
| Each tour bus | +12 |
| Noise | normal, sd 15 |

Snow comes in December to February. After a news day it snows 70% of the time; without news, 3%. The road closes
on 35% of snow days.

## Decision numbers (step 4)

A bowl sells for $9 and costs $3 to prepare. Unsold bowls are thrown away. Prep amounts 180 to 360.

## Run order

```text
python data/generate.py
python src/train.py
python src/simulate.py
python src/decide.py
streamlit run app.py
```
