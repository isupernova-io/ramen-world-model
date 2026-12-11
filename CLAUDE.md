# Ramen World Model: project rules

A small world model that tells a Thruway ramen shop near Buffalo how many bowls to prepare tomorrow. The plan is in
`PLAN.md`: six steps (observation, see, look ahead, choose, action, use). Follow it and keep it up to date when a
step changes.

## Secrets
- `GEMINI_API_KEY` lives in `.env`. **Never** print it, log it, echo it, `cat` or read `.env`, or write the key
  into code, tests, outputs, commits or messages.
- Load it only with `python-dotenv` (`load_dotenv()` then `os.getenv("GEMINI_API_KEY")`). If it is missing, fall
  back gracefully, never crash.
- `.env` stays in `.gitignore`.

## Environment
- Windows, Python 3.12, **CPU only**. Never use CUDA or MPS. In Lightning, set `accelerator="cpu"`.
- Always use the project venv: `.venv\Scripts\python.exe` (no need to activate it). Example:
  `.venv\Scripts\python.exe -m pytest`.
- Install torch only from `https://download.pytorch.org/whl/cpu`. Pin every package in `requirements.txt`, and
  update that file when adding one.
- Run everything from the project root, with paths relative to it.

## Data
- `data/sales.csv` is the source of truth. Only `scripts/nightly.py` changes it, and only by appending the next
  day, after checking the date and writing atomically. Never edit or rewrite past rows. The nightly run logs to
  `data/forecast_log.csv` and reads new days from `data/inbox.csv`.
- The demo never touches the real files: it uses `data/demo_*.csv` and `outputs/demo/`.
- `snow_news` on day *t* is the evening forecast for day *t+1*.
- In the story, today is 2026-12-31 (the last row), with snow news tonight. Tomorrow, 2027-01-01, is a holiday.

## Modeling rules
- **No leakage.** Only the calendar and the news are known ahead. Snow, road closure and buses are scenario inputs:
  real values in training, simulated values at forecast time. Bowls are observed only.
- Probabilities and averages (P(snow | news), P(closed | snow), mean buses) are measured from the data, never
  hard-coded.
- Every simulated future goes through the trained model, never a hand-written formula.
- Reproducible: fix the random seeds (`lightning.seed_everything`, numpy, torch).
- Training: learning rate 0.01, 25 epochs, no early stopping. Validation: the last 60 days, rolling one day ahead,
  compared with the "same as last week" baseline.
- Economics defaults: price $9, cost $3, leftovers wasted. Keep them as parameters, not buried constants.

## Code and outputs
- Code in `src/` as small, plain modules. Scripts in `scripts/`, the app in `app.py`, tests in `tests/`.
- Charts, models, futures and plans go to `outputs/` (git-ignored). Save charts with matplotlib's `Agg` backend; no
  pop-up windows.
- Tests (pytest) check what the owner knows: a road closure raises the forecast, snow with the road open lowers it,
  more buses raise it. Run them after changing the features or the model.
- Explain results in plain words for a shop owner, with numbers in bowls and dollars.
