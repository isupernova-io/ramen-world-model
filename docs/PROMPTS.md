# The prompts, step by step

These are the instructions given to Claude while building this project, in order. Paste them into Claude Code
(in VS Code or a terminal) in an empty folder to build your own version. Check each result before the next one.

## Plan

> I run a ramen shop at a highway rest stop. I want a small world model that tells me how many bowls to prepare
> tomorrow, especially when the news says snow. Plan it in six steps: observation, see, look ahead, choose,
> action, use. Everything runs locally on my laptop, CPU only. Use synthetic data with rules we plant on purpose,
> so we can check the model learned them. Write the plan as PLAN.md and the project rules as CLAUDE.md.

## 1. Observation

> Create data/generate.py. Generate three years of daily sales for the shop, ending on a day when the evening
> news says snow tomorrow. Planted rules: base 200 bowls, weekends +40, holidays +30, a snow-news day +25,
> snow with the road open −30, snow with the road closed +60 (stranded drivers), each tour bus +12, noise sd 15.
> After a news day it snows 70% of the time; the road closes on 35% of snow days. Save data/sales.csv and plot
> one winter month with the news, snow and closure days marked.

> Only 6 road-closure days in three years is too few to learn from. Make snow news more frequent in winter.

## 2. See

> Create src/features.py. Build features for forecasting: day of week, month, holiday, snow news today and
> yesterday, last week's sales. Split them into known ahead (calendar, news), scenario inputs we will vary in the
> simulation (snow, road closure, buses), and observed only (bowls).

## 3. Look ahead: train

> Create src/train.py. Train a Temporal Fusion Transformer with quantile loss on CPU. Validate on the last 60
> days, one day ahead at a time, not on a single day. Report the average error, compare it with simply using
> last week's sales, and save the model and a forecast-versus-actual chart.

## 3. Look ahead: 1,000 tomorrows

> Create src/simulate.py. For tomorrow, sample 1,000 futures: snow with the chance the news gives, the road
> closes on 35% of snow days, buses follow a Poisson distribution. Run every future through the trained model,
> not a hand-written formula, and draw one value from the model's range for each. Save the results and a fan
> chart colored by no snow, snow with the road open, and snow with the road closed.

## Human check

> The three kinds of future come out almost the same (220, 218, 225 bowls), but the planted rules say they
> should be far apart. Find out why.

*(The model's answers came back sorted by future name, "future_1, future_10, future_100...", so they were
matched to the wrong futures. Fixed by matching on the returned index.)*

> Write tests that check the model learned the planted rules: with everything else fixed, a road closure must
> raise the forecast, snow with the road open must lower it, and more buses must raise it.

## 4. Choose and 5. Action

> Create src/decide.py. A bowl sells for $9 and costs $3 to prepare; leftovers are thrown away. For each prep
> amount from 150 to 360, compute the expected profit over the 1,000 futures and pick the best. Turn it into
> tomorrow's prep and staff list, and plot the profit curve.

## 6. Use: dashboard and Gemini

> Create app.py with Streamlit: tomorrow's recommended bowls, the 1,000 futures, the profit curve, the prep list,
> and the last 60 days of forecast versus actual. Put the scenario (snow chance, road closure chance, buses,
> price, cost) in the sidebar. Add an "Explain with Gemini" button that calls the Gemini API (free tier) through
> src/explain.py. Read GEMINI_API_KEY from .env with python-dotenv. If there is no key, show a fixed sentence
> with the numbers instead. Gemini must only put our numbers into words.

## 6. Use: every night

> Create scripts/nightly.py: add the day's sales, log forecast and actual, retrain once a week, plan tomorrow,
> and warn when the 7-day error is more than twice the validation error. Add a demo that makes up a few weeks of
> sales where a new highway exit opens halfway, so we can see the alarm. Show me how to schedule it with Windows
> Task Scheduler.

> The alarm went off before the change. The nightly forecast doesn't know tomorrow's weather, so single days miss
> more than in validation. Warn only when the misses pile up on one side: the 7-day average of forecast minus
> actual.

## Human check: Gemini

> The newest Gemini model times out on the free tier, and its answer mixed up the numbers ("snow with the road
> open, 225 bowls"; that is the no-snow number). Use a faster model, add a timeout, switch to another model when
> one is busy, and give Gemini the facts as plain sentences with the reason for each number, so it cannot mix them up.
