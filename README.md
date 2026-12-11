# Ramen World Model

**How many bowls should a rest-stop ramen shop prepare tomorrow, when the news says snow?**

Build your own small world model with Claude Code in VS Code, step by step, on your laptop (CPU only).
This repository holds what you start with in the NovaPunk AI video **"How to Build Your World Model with Claude Code"** (https://youtu.be/zCEQGKQ8AME):
the shop's six-year sales log and the guide. You build the rest.

![The dashboard you will build](docs/dashboard.png)

## Start here

1. Get the tools: Claude Pro or higher, VS Code with the Claude Code extension, Python 3.12, and a free Gemini
   API key.
2. Download this repository (**Code → Download ZIP**) into `C:\ramen`, so you have `C:\ramen\data\sales.csv`.
3. Put your Gemini key in `C:\ramen\.env`: `GEMINI_API_KEY=your-key`.
4. Open `C:\ramen` in VS Code and follow **[the guide](docs/MANUAL.md)**, one prompt per step (each is also a file in `prompts/`).

The guide covers setup on Windows, macOS and Linux, every prompt from the video, what to check after each step,
and what to do when something goes wrong.

## What's here

| File | What it is |
|---|---|
| `data/sales.csv` | The shop's daily sales, 2021-01-01 to 2026-12-31 |
| `docs/MANUAL.md` | The guide: setup, prompts, checks, troubleshooting |
| `prompts/` | Every prompt from the video, one text file per step |
| `docs/dashboard.png` | What the finished dashboard looks like |

The finished project from the video is on the **`finished`** branch, to compare when you're stuck.

The shop and its data are fictional (synthetic), made for this tutorial.

## License

MIT
