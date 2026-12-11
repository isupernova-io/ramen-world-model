# Plan: a world model for tomorrow's ramen prep

**Question:** how many bowls should the shop prepare tomorrow, especially when the evening news says snow?

**Setup:** a ramen shop in a New York State Thruway service area near Buffalo, in the lake-effect snow belt. Everything
runs locally on a laptop: CPU only, Python 3.12, in `.venv`.

**Data:** `data/sales.csv` holds 2,191 days, from 2021-01-01 to 2026-12-31. In the story, today is Thursday,
2026-12-31. The evening news said snow, and tomorrow is New Year's Day, a holiday.

| Column | Meaning |
|---|---|
| `date` | the day |
| `bowls` | bowls sold that day (the target) |
| `holiday` | 1 on a public holiday |
| `snow_news` | 1 if **that evening's** news said snow **tomorrow** |
| `snow` | 1 if it snowed that day |
| `road_closed` | 1 if the Thruway was closed by snow |
| `buses` | tour buses that stopped |

A first look at the data: 2,191 days in all, with 267 snow-news evenings, 214 snow days, 85 road closures and 42
holidays. The average is about 238 bowls a day, with a range of 156 to 412.

## The idea

A world model has two parts. The first learns how the shop's world works: how sales respond to the calendar, snow, a
closed road and tour buses. The second imagines many possible tomorrows and picks the prep that pays best across all
of them. Tonight the news is known, but tomorrow's snow, a road closure and the number of buses are not. So we don't
forecast one number. We simulate 1,000 tomorrows and choose against all of them.

## The six steps

| # | Step | What it does | Files | Output |
|---|---|---|---|---|
| 1 | **Observation** | Look at the sales log: averages by weather and road, how often snow follows the news, how often the road closes on a snow day | `src/observe.py` | numbers printed, charts in `outputs/` |
| 2 | **See** | Turn raw rows into features, split by what we know tonight | `src/features.py` | feature table and feature groups |
| 3 | **Look ahead** | Train a forecaster, then simulate 1,000 tomorrows through it | `src/train.py`, `src/simulate.py`, `tests/` | model, validation chart, futures chart |
| 4 | **Choose** | Find the prep amount with the best expected profit | `src/decide.py` | best prep and profit curve |
| 5 | **Action** | Turn the choice into tomorrow's prep and staff list | `src/decide.py` | `outputs/plan_tomorrow.*` |
| 6 | **Use** | A dashboard, a plain-language explanation and a nightly run | `app.py`, `src/explain.py`, `scripts/nightly.py` | Streamlit app, forecast log, drift alarm |

### 1. Observation

`src/observe.py` reads `data/sales.csv` and reports:

- the number of days;
- the average bowls on days with no snow, with snow and the road open, and with snow and the road closed;
- **P(snow tomorrow | snow news tonight)**: how often it snows the day after a snow-news evening;
- **P(road closed | snow)**: how often the road closes on a snow day;
- the average number of buses a day.

It also plots one winter month with the news, snow and closure days marked, and saves the chart to `outputs/`. The
probabilities and the bus average measured here feed step 3. They are computed from the data, never typed in by hand.

### 2. See

`src/features.py` builds one feature table with three groups:

| Group | Features | Why |
|---|---|---|
| **Known ahead** | day of week, month, holiday, snow news today and yesterday, last week's sales (bowls 7 days earlier) | We know these tonight, for tomorrow |
| **Scenario inputs** | snow, road closed, buses | Unknown tonight: the simulation varies them |
| **Observed only** | bowls | Known only after the day |

Each row is a target day, planned on the evening before. "Snow news today" is the news aired that evening, which
is the forecast for the target day. The news aired on the target day itself is about the day after, so it is not
used. Last week's sales come from past bowls, but they are already known the night before a one-day forecast.

The rule that matters: snow and road closure are **not** known ahead. Only the news is. The model may use them in
training, but at forecast time they come from the simulated scenario, never from the real future.

### 3. Look ahead

**3a. Train** (`src/train.py`)
- A Temporal Fusion Transformer (PyTorch Forecasting) with quantile loss, on CPU. It gives a range, not just one
  number.
- Steady training, because snow and closure days are rare: learning rate 0.01, a full 25 epochs with no early
  stopping, and a fixed random seed.
- Validation on the last 60 days, one day ahead at a time (rolling), never on a single day.
- The average error is compared with the baseline "same as last week". The model must beat that baseline clearly.
- Saves the model to `outputs/` and a forecast-versus-actual chart.

**3b. Simulate** (`src/simulate.py`)
- Samples 1,000 futures for tomorrow:
  - snow ~ Bernoulli(P(snow | news)) if the news said snow, else the base snow rate;
  - road closed ~ Bernoulli(P(closed | snow)) on snow days, else 0;
  - buses ~ Poisson(average buses from the log).
- **Every future runs through the trained model**, never a hand-written formula. One value is drawn from the model's
  quantile range for each future.
- Saves the futures and a chart colored by: no snow / snow with the road open / snow with the road closed.
- Check: the gaps between the groups must match the log on like-for-like days (snow with the road open lowers sales,
  a closed road raises them). If the model flattens these gaps, find out why and fix it, still through the model.

**3c. Tests** (`tests/`)
With everything else fixed, the model must show:
- a road closure **raises** the forecast;
- snow with the road open **lowers** it;
- more buses **raise** it.

### 4. Choose

`src/decide.py`: a bowl sells for $9 and costs $3 to prepare, and leftovers are thrown away.

For each prep amount q from 150 to 360:

`profit(q, demand) = 9 * min(q, demand) - 3 * q`

The script averages this profit over the 1,000 futures and picks the q with the highest expected profit. It also
plots the profit curve. As a sanity check, the answer should sit near the 67th percentile of the simulated demand,
because (9 - 3) / 9 = 0.67. This is the newsvendor rule.

### 5. Action

`src/decide.py` turns the best q into a short plan for tomorrow: bowls to prep, the ingredients that scale with
bowls, and how many staff to schedule, plus the expected profit and the chance of selling out. It saves the plan to
`outputs/`.

### 6. Use

- **`app.py` (Streamlit):** tomorrow's recommended bowls, the 1,000 futures, the profit curve, the prep list, and the
  last 60 days of forecast versus actual. The sidebar holds the scenario: snow chance, road closure chance, buses,
  price and cost.
- **`src/explain.py`:** an "Explain with Gemini" button. It loads `GEMINI_API_KEY` from `.env` with python-dotenv,
  uses `gemini-2.5-flash-lite` with a 15-second timeout, and tries another model if that one is busy. Gemini only
  puts our numbers into words, and gets each number with its reason. Without a key, the app shows a fixed sentence
  with the numbers.
- **`scripts/nightly.py`:** each night it adds the day's sales, logs the forecast and the actual, retrains once a
  week and plans tomorrow. It warns when the forecast keeps missing in the same direction, that is, when the 7-day
  average of (forecast - actual) is more than twice the validation error. It includes a demo with made-up weeks in
  which a new highway exit opens, so the alarm can be seen. It is scheduled with Windows Task Scheduler.

## Project layout

```text
C:\ramen
├── data/sales.csv          input, never edited
├── src/                    observe, features, train, simulate, decide, explain
├── tests/                  pytest checks of what the model learned
├── scripts/nightly.py      nightly update, retrain and drift alarm
├── app.py                  Streamlit dashboard
├── outputs/                charts, model, futures, plans (git-ignored)
├── .venv/                  virtual environment (git-ignored)
├── requirements.txt        pinned versions
├── PLAN.md, CLAUDE.md
└── .env                    GEMINI_API_KEY (never read aloud, printed or committed)
```

## Libraries

CPU-only PyTorch (from `https://download.pytorch.org/whl/cpu`), PyTorch Forecasting with Lightning, pandas, numpy,
matplotlib, Streamlit, google-genai, python-dotenv and pytest. The exact versions are in `requirements.txt`. They
match the "Tested versions" table in `docs/MANUAL.md`.
