# How to Build Your World Model with Claude Code: the guide

This is the guide for the NovaPunk AI video **"How to Build Your World Model with Claude Code"** (https://youtu.be/zCEQGKQ8AME). You play the owner of a ramen
shop in a service area on the New York State Thruway near Buffalo, right in the lake-effect snow belt. You have
six years of daily sales. With Claude Code in VS Code, you build a small
world model that tells you how many bowls to prepare tomorrow, even when the evening news says snow.

You don't write the code yourself. You give Claude Code one prompt per step, read what it made, and check the
result. Everything runs on your own laptop, CPU only.

> **Reading this file:** it looks best on GitHub, or in VS Code with **Ctrl+Shift+V** (preview). In Notepad
> you will see the raw `#` and `**` marks.

**Contents**

1. [What you need](#1-what-you-need)
2. [Before you start (Windows)](#2-before-you-start-windows)
3. [macOS and Linux](#3-macos-and-linux)
4. [The shop's data](#4-the-shops-data)
5. [Build it, step by step](#5-build-it-step-by-step)
6. [Tested versions](#6-tested-versions)
7. [When something goes wrong](#7-when-something-goes-wrong)
8. [Compare with the finished project](#8-compare-with-the-finished-project)

---

## 1. What you need

| What | Where | Note |
|---|---|---|
| Claude Pro plan or higher | [claude.ai](https://claude.ai) | Claude Code needs a paid plan |
| VS Code | [code.visualstudio.com](https://code.visualstudio.com/) | |
| Claude Code for VS Code | [code.claude.com/docs/en/vs-code](https://code.claude.com/docs/en/vs-code) | Install it from the Extensions view and sign in |
| Python 3.12 | [python.org/downloads](https://www.python.org/downloads/) | On Windows, tick **Add python.exe to PATH** |
| A free Gemini API key | [Google AI Studio](https://aistudio.google.com/apikey) | Used only for the "Explain" button in step 6 |
| Git (optional) | [git-scm.com](https://git-scm.com/) | Only if you prefer `git clone` to a ZIP |

The video also uses the Claude app (Cowork) to talk the idea through before coding. That part is optional.

## 2. Before you start (Windows)

Do this once, before the first prompt. In the video, all of this is already done.

**1. Get the shop's data into `C:\ramen`.** Either:

- **ZIP:** on [the project page](https://github.com/isupernova-io/ramen-world-model) click **Code → Download
  ZIP**, unzip it, and rename the folder to `C:\ramen`; or
- **Git:** in PowerShell, run

  ```powershell
  git clone https://github.com/isupernova-io/ramen-world-model C:\ramen
  ```

Either way you should now have `C:\ramen\data\sales.csv`. That folder is your project: Claude Code will build
everything else in it.

**2. Put your Gemini key in `C:\ramen\.env`.** Create a file named `.env` (no other name, no `.txt`) in
`C:\ramen` with one line:

```text
GEMINI_API_KEY=paste-your-key-here
```

Keep this file to yourself. Never paste the key into a chat, a prompt, or a screenshot.

**3. Open the folder.** Start VS Code, choose **File → Open Folder → `C:\ramen`**, and open the Claude Code
panel with the Claude Code icon (if you can't find it, type "Claude Code" in the Command Palette, **Ctrl+Shift+P**).
The first time, it asks you to sign in: choose your **Claude account (subscription)**, not an API key. An API key
is billed separately, per use.

**4. Check Python.** In VS Code's terminal (**Terminal → New Terminal**):

```powershell
py -3.12 --version
```

It should print `Python 3.12.x`. You don't need to create a virtual environment yourself: Claude Code does that in
step 0.

## 3. macOS and Linux

Everything works the same, with these differences:

| Windows | macOS / Linux |
|---|---|
| `C:\ramen` | `~/ramen` |
| `py -3.12` | `python3.12` |
| `.venv\Scripts\python.exe` | `.venv/bin/python` |
| Windows Task Scheduler (step 6) | `cron` |

In the prompts below, change "Windows Task Scheduler" to "cron". Claude Code adapts the rest to your system by
itself.

## 4. The shop's data

`data/sales.csv` holds one row per day, from 2021-01-01 to 2026-12-31 (2,191 days). The last day is today in the
story: Thursday, December 31, 2026. The evening news just said snow tomorrow, New Year's Day.

| Column | Meaning |
|---|---|
| `date` | the day |
| `bowls` | bowls sold that day |
| `holiday` | 1 on a public holiday |
| `snow_news` | 1 if that evening's news said snow tomorrow |
| `snow` | 1 if it snowed that day |
| `road_closed` | 1 if the highway was closed by snow |
| `buses` | tour buses that stopped |

The shop and its data are fictional (synthetic), made for this tutorial.

## 5. Build it, step by step

**How each step works**

1. Every prompt is also a small text file in the `prompts` folder (`prompts/0_plan.txt` and so on). Open the
   step's file in VS Code, press **Ctrl+A** and **Ctrl+C**, click the Claude Code input box, press **Ctrl+V** and
   **Enter**. (On GitHub you can also use the copy button at the top right of each box below.)
2. Claude Code plans, writes files and runs them. In **Auto** mode (the default) it goes ahead with low-risk work
   by itself and asks only when needed. When it asks, read what it wants to do, then allow it.
3. Check the result with the **Check** list before you go on. If something is off, say so in plain words: that is
   your job as the owner.

Keep this guide closed in VS Code while you work: Claude Code attaches the open file to your message, and with the
whole guide attached it may run ahead into later steps. An open prompt file is fine.

**Your numbers will differ a little from the video.** Claude writes slightly different code each time, and
training has some randomness. Use the **Check** lists, not exact numbers.

### Step 0. Plan

File: `prompts/0_plan.txt`

```text
I run a ramen shop in a New York State Thruway service area near Buffalo, in the lake-effect snow belt. My
daily sales for the last six years are in data/sales.csv
(columns: date, bowls, holiday, snow_news, snow, road_closed, buses). I want a small world model that tells me
how many bowls to prepare tomorrow, especially when the evening news says snow. Plan it in six steps:
observation, see, look ahead, choose, action, use. Everything runs locally on my laptop, CPU only, Python 3.12.
Write the plan as PLAN.md and the project rules as CLAUDE.md. My Gemini API key is already in .env: never print
it or write it into code. Then create a virtual environment in .venv and install what the plan needs: the
CPU-only PyTorch, PyTorch Forecasting, Streamlit, google-genai, python-dotenv and pytest. Save the versions to
requirements.txt.
```

**Check**
- `PLAN.md` lists the six steps and which file does each one.
- `CLAUDE.md` holds the project rules. Claude Code reads it at the start of every session.
- A `.venv` folder exists and `requirements.txt` lists the libraries.

### Step 1. Observation: look at the sales log

File: `prompts/1_observation.txt`

```text
Look at data/sales.csv. Tell me: the number of days; the average bowls on days with no snow, with snow and the
road open, and with snow and the road closed; how often it snows the day after a snow-news evening; and how often
the road closes on a snow day. Plot one winter month with the news, snow and road-closure days marked. Save
charts to outputs/.
```

**Check**
- 2,191 days.
- Averages near **237** (no snow), **212** (snow, road open) and **302** (snow, road closed). Snow keeps people
  home, but a closed Thruway strands drivers at the service area.
- It snows after about **70%** of snow-news evenings; the road closes on about **40%** of snow days.

### Step 2. See: features

File: `prompts/2_see.txt`

```text
Create src/features.py. Build features for forecasting: day of week, month, holiday, snow news today and
yesterday, last week's sales. Split them into known ahead (calendar, news), scenario inputs we will vary in the
simulation (snow, road closure, buses), and observed only (bowls).
```

**Check**
- Three groups: known ahead, scenario inputs, observed only.
- Snow and road closure are **not** known ahead. We only know the news.

### Step 3a. Look ahead: train

File: `prompts/3a_train.txt`

```text
Create src/train.py. Train a Temporal Fusion Transformer with quantile loss on CPU. Validate on the last 60
days, one day ahead at a time, not on a single day. Report the average error, compare it with simply using
last week's sales, and save the model and a forecast-versus-actual chart. Snow and closure days are rare, so
keep the training steady: learning rate 0.01, a full 25 epochs without early stopping, and a fixed random seed.
```

Training takes about 2 to 5 minutes on a laptop CPU.

**Check**
- The model's average error is clearly lower than "last week's sales" (about 38 bowls on this data). In the
  video's run the model came in at 15.7 against 37.7; your number will differ a little.
- In the chart, the forecast follows the real sales, including the snow days.

### Step 3b. Look ahead: 1,000 tomorrows

File: `prompts/3b1_futures.txt`

```text
Create src/simulate.py. For tomorrow, sample 1,000 futures: snow with the chance we measured in step 1 after a
snow-news evening, a road closure with the measured chance on snow days, and buses from a Poisson distribution
with the average from the log. Run every future through the trained model, not a hand-written formula, and draw
one value from the model's range for each. Save the results and a chart of the 1,000 futures colored by no snow,
snow with the road open, and snow with the road closed.
```

**Check (the owner's check)**
- The three kinds of future land in the same order as the sales log: snow with the road closed highest, snow with
  the road open lowest.
- Compare the **gaps from "no snow"**, not the averages themselves (tomorrow is one particular day, a holiday).
  Expect snow with the road open about **25 bowls lower** and a closure about **50 bowls higher**.
- Why 50 and not the log's raw 65: closure days in the log are more often holidays and evenings with snow news
  (a rush nobody knows a day ahead), and they fall in winter. Compare like-for-like days and a closure adds about
  50. In the video's run the futures came out −28 and +63.
- Only if the gaps come out much smaller (less than half: under about 12 and 25), tell Claude
  (`prompts/3b2_fix_if_too_close.txt`). Skip this file when the gaps look right:

  ```text
  The gaps between the kinds of future are much smaller than they should be (about 25 bowls lower with snow and the road open, about 50 higher with the road closed, on like-for-like days in the sales log). Find out why and fix it. Every future must still run through the trained model.
  ```

### Step 3c. Test what the owner knows

File: `prompts/3c_tests.txt`

```text
Write tests that check the model learned what I know about my shop: with everything else fixed, a road closure
must raise the forecast, snow with the road open must lower it, and more buses must raise it. Run them.
```

**Check**
- All tests pass. If one fails, don't change the test to make it pass: ask Claude why the model disagrees.

### Steps 4 and 5. Choose and act

File: `prompts/4-5_choose_and_act.txt`

```text
Create src/decide.py. A bowl sells for $9 and costs $3 to prepare; leftovers are thrown away. For each prep
amount from 150 to 360, compute the expected profit over the 1,000 futures and pick the best. Turn it into
tomorrow's prep and staff list, and plot the profit curve.
```

**Check**
- The best prep amount is **above** the most likely sales. A missed sale loses $6, a leftover bowl only $3, so
  it pays to prepare a little extra. In the video's run: 267 bowls, with the most likely sales about 242.
- The prep list has noodles, broth, eggs, green onion and cooks.

### Step 6a. Use: the dashboard and Gemini

File: `prompts/6a_dashboard.txt`

```text
Create app.py with Streamlit: tomorrow's recommended bowls, the 1,000 futures, the profit curve, the prep list,
and the last 60 days of forecast versus actual. Put the scenario (snow chance, road closure chance, buses,
price, cost) in the sidebar. Add an "Explain with Gemini" button that calls the Gemini API through
src/explain.py, reading GEMINI_API_KEY from .env with python-dotenv. Use gemini-2.5-flash-lite with a 15-second
timeout, and try another model if that one is busy. Give Gemini our numbers as plain sentences with the reason
for each, and tell it only to put them into words. If there is no key, show a fixed sentence with the numbers.
Then start the dashboard.
```

**Check**
- The dashboard opens in your browser (usually `http://localhost:8501`).
- Move the snow chance down: the recommended bowls and the range change.
- "Explain with Gemini" gives a few sentences that use **the same numbers** as the dashboard. Gemini only
  explains; the numbers always come from your world model.

On Google's free tier, what you send may be used to improve Google's products. That is fine for this fictional
data; for a real shop's data, use a paid tier or a local model.

### Step 6b. Use: every night

File: `prompts/6b_nightly.txt`

```text
Create scripts/nightly.py: add the day's sales, log forecast and actual, retrain once a week, plan tomorrow,
and warn when the forecast keeps missing in the same direction: the 7-day average of forecast minus actual is
more than twice the validation error. Add a demo that makes up a few weeks of sales where a new highway exit
opens halfway, so we can see the alarm. Run the demo, then show me how to schedule the nightly run with Windows
Task Scheduler.
```

**Check**
- In the demo, the alarm stays quiet before the change and goes off a few days after it.
- Single bad days don't set it off. Only misses that pile up on one side do.
- The demo can take about 10 minutes, because it retrains the model once a week like the real nightly run
  (about 2 to 3 minutes each time). The log keeps moving between retrains.

That's the whole world model: observe, see, look ahead, choose, act, use.

## 6. Tested versions

The finished project was tested on Windows 11, Python 3.12, CPU only (December 2026):

| Library | Version |
|---|---|
| torch (CPU) | 2.15.0 |
| numpy | 2.5.5 |
| pandas | 3.0.6 |
| matplotlib | 3.11.2 |
| lightning | 2.6.6 |
| pytorch-forecasting | 1.8.0 |
| streamlit | 1.68.0 |
| altair | 6.4.0 |
| google-genai | 3.8.0 |
| python-dotenv | 1.2.4 |
| pytest | 9.2.0 |

If installs fail or the libraries don't work together, tell Claude Code:

```text
Install exactly the versions in the "Tested versions" table of docs/MANUAL.md. Install the CPU-only torch first
from https://download.pytorch.org/whl/cpu.
```

## 7. When something goes wrong

| Problem | What to do |
|---|---|
| `py -3.12` is not found | Install Python 3.12 from python.org with **Add python.exe to PATH** ticked, then restart VS Code. |
| PowerShell won't run `.venv\Scripts\activate` | You don't need to activate it. Ask Claude Code to run `.venv\Scripts\python.exe` directly. |
| PyTorch download is huge or fails | Ask for the **CPU-only** PyTorch from `https://download.pytorch.org/whl/cpu`. |
| Library errors after installing | Use the versions in [Tested versions](#6-tested-versions). |
| Training takes very long | Close other heavy programs. An older laptop can take 5 to 10 minutes. |
| Your numbers differ from the video | Normal. Use the **Check** lists. |
| A file errors out | Paste the error into Claude Code and say "This fails. Fix it." |
| Claude says it's done but you see a problem | Say what you see, in plain words, as the owner would. |
| "Explain with Gemini" says busy or times out | Free-tier limits. Wait a minute and try again; the app should try another model. |
| "Explain with Gemini" shows a fixed sentence | The key isn't found: check that `C:\ramen\.env` exists and starts with `GEMINI_API_KEY=`, then restart the dashboard. |
| Claude Code wants to read or print `.env` | Say no. The code only needs to load it with python-dotenv. |

## 8. Compare with the finished project

The project built in the video is on the **`finished`** branch. On GitHub, switch the branch menu from the default
branch to `finished`, or clone it into another folder:

```powershell
git clone -b finished https://github.com/isupernova-io/ramen-world-model C:\ramen-finished
```

Use it to compare when you're stuck, not to copy. The point is that you built your own.
