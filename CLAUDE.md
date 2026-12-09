# Rules for Claude Code in this project

- Read PLAN.md first. Build one step at a time, in the order of the six steps.
- Everything runs locally on CPU. No cloud services except the optional Gemini call in `src/explain.py`.
- The data is synthetic. Say so in every chart title or caption ("synthetic data").
- The simulation must run every future through the trained model, never through a hand-written formula.
- Keys live only in `.env` (read with python-dotenv). Never print a key, never write one into code or git.
- The app must still work without a key: show a fixed sentence with the numbers instead of the Gemini answer.
- Files write to `data/`, `models/` and `outputs/` with paths relative to the project folder.
- Keep each file short and readable; this code is shown to viewers.
- After each step, run it and show the numbers and the chart before moving on.
- Run `python -m pytest -q` before saying a step is done.
