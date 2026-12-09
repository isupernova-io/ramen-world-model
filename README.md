# Ramen World Model

**How many bowls should a rest-stop ramen shop prepare tomorrow, when the news says snow?**

A small world model you can run on a laptop, CPU only. It was built step by step with Claude Code for the
NovaPunk AI video "Build a World Model with Claude". The data is **synthetic**: three years of daily sales made
from rules we planted on purpose, so you can check that the model learns them.

![1,000 possible tomorrows](docs/fan.png)

## The six steps

| Step | What it does | File |
|---|---|---|
| 1. Observation | Make three years of daily sales with planted rules | `data/generate.py` |
| 2. See | Features; which ones are known ahead | `src/features.py` |
| 3. Look ahead | Train a Temporal Fusion Transformer; check the last 60 days one day at a time | `src/train.py` |
| 3. Look ahead | Run 1,000 possible tomorrows through the trained model | `src/simulate.py` |
| 4. Choose | The prep amount with the highest expected profit | `src/decide.py` |
| 5. Action | Tomorrow's prep and staff list | `src/decide.py` |
| 6. Use | Dashboard, Gemini explanation, nightly run with an error alarm | `app.py`, `src/explain.py`, `scripts/nightly.py` |

The planted rules and the decision numbers are in [PLAN.md](PLAN.md).

## Setup

Python 3.10 to 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # smaller CPU-only PyTorch
pip install -r requirements.txt
```

## Run

```bash
python data/generate.py      # 1. data/sales.csv and a winter chart
python src/train.py          # 3. train (about 1 to 2 minutes on a laptop CPU)
python src/simulate.py       # 3. 1,000 tomorrows
python src/decide.py         # 4-5. best prep amount and the prep list
python -m pytest -q          # did the model learn the planted rules?
streamlit run app.py         # 6. the dashboard
```

Charts and numbers go to `outputs/`. Training has some randomness, so on another computer your numbers can be a
little different (for example 235 instead of 240 bowls); the story stays the same. The repository already includes
a trained model, so `streamlit run app.py` also works right after setup.

## Gemini explanation (optional, free)

The dashboard's "Explain with Gemini" button turns the numbers into three plain sentences for the owner.

1. Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and paste the key after `GEMINI_API_KEY=`.
3. Restart the dashboard.

The app uses `gemini-2.5-flash-lite` and tries other models if that one is busy or retired. To pick another
model, set `GEMINI_MODEL` in `.env`.

Without a key the app still works and shows a fixed sentence with the same numbers. The numbers always come from
the world model; Gemini only puts them into words. `.env` is in `.gitignore`, so your key stays on your computer.
On the free tier, Google may use what you send to improve its products: fine for this synthetic data, but for a
real shop's data use a paid tier or a local model.

## Every night (step 6)

```bash
python scripts/nightly.py
```

Adds the day's result to the forecast log, retrains on Sunday nights, plans tomorrow, and prints a warning when
the forecast keeps missing in the same direction: the 7-day average of (forecast minus actual) goes past twice the
validation error. Single days miss both ways and cancel out; a real change in the world makes the misses pile up.

To watch the alarm without waiting three weeks:

```bash
python scripts/nightly.py --demo 24 --world-changes-after 12
```

It makes up 24 nights of sales; after night 12 a new highway exit opens and 60 fewer customers stop by.

To run it every night on Windows (Task Scheduler), in PowerShell from the project folder:

```powershell
schtasks /Create /SC DAILY /ST 23:30 /TN "RamenWorldModel" /TR "`"$PWD\.venv\Scripts\python.exe`" `"$PWD\scripts\nightly.py`""
```

On macOS or Linux, use cron: `30 23 * * * cd /path/to/ramen-world-model && .venv/bin/python scripts/nightly.py`.

## Use it for your own shop

Replace `data/sales.csv` with your own daily rows (same columns), retrain, and change the price, cost and prep
list in `src/decide.py`. A model trained on these synthetic rules knows nothing about a real shop.

## License

MIT
