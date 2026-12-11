"""Step 6, Use: explain tomorrow's plan in plain words with Gemini.

Our numbers go to Gemini as plain sentences, each with its reason. Gemini is told only to put them
into words: no new numbers, no new advice.

The key is read from .env with python-dotenv (GEMINI_API_KEY) and is never printed or logged.
Model: gemini-2.5-flash-lite with a 15-second timeout; if it is busy or times out, the next model is tried.
Without a key (or if every model fails), a fixed sentence with the numbers is returned instead.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]
TIMEOUT_MS = 15_000

INSTRUCTIONS = (
    "You help the owner of a ramen shop in a New York State Thruway service area. "
    "Below are facts from the shop's forecasting model, each with its reason. "
    "Put them into a short, friendly explanation for the owner: one paragraph of 4 to 6 sentences, plain words, "
    "no jargon, no headings, no bullet points. Lead with how many bowls to prepare. "
    "Use ONLY these facts. Do not add, change, round or calculate any number. "
    "Do not add advice, causes or warnings that are not in the facts."
)


@dataclass
class Explanation:
    text: str
    source: str  # the model used, or why the fixed sentence was used


# --- Our numbers as plain sentences with reasons ---------------------------------------------
def facts(d: dict, scenario: dict, fut_summary: dict, metrics: dict | None = None) -> list[str]:
    """d: decide.decide() output; scenario: snow/closure/bus/news; fut_summary: simulate.summarize()."""
    k = fut_summary["by_kind"]
    p = fut_summary["percentiles"]
    news = "said snow" if scenario.get("snow_news_tonight") else "did not say snow"
    out = [
        f"Prepare {d['best_prep']} bowls tomorrow. Reason: across 1,000 simulated tomorrows, this amount gives "
        f"the highest average profit.",
        f"The expected profit is ${d['expected_profit']:,.0f}. Reason: each bowl sells for ${d['price']:.0f} and "
        f"costs ${d['cost']:.0f} to prepare, and leftovers are thrown away.",
        f"The most likely sales are {p['p50']} bowls, and 9 in 10 futures fall between {p['p05']} and {p['p95']}. "
        f"Reason: that is the spread of the 1,000 simulated tomorrows.",
        f"The plan prepares more than the most likely sales. Reason: a customer turned away costs "
        f"${d['price'] - d['cost']:.0f} of profit, while a leftover bowl costs only ${d['cost']:.0f}.",
        f"The chance of snow tomorrow is {scenario['p_snow']:.0%}. Reason: tonight's news {news}, and this is the "
        f"chance used for tomorrow.",
        f"If it snows, the chance the Thruway closes is {scenario['p_closed']:.0%}. Reason: this is the chance used "
        f"for a road closure on a snow day.",
        f"About {scenario['mean_buses']:.1f} tour buses are expected. Reason: this is the average used for buses.",
    ]
    parts = []
    for name, phrase in [("No snow", "with no snow"), ("Snow, road open", "with snow and the road open"),
                         ("Snow, road closed", "with snow and the road closed")]:
        if k.get(name, {}).get("futures"):
            parts.append(f"{k[name]['mean_bowls']:.0f} bowls {phrase}")
    if parts:
        out.append("Average sales by kind of day: " + "; ".join(parts) + ". Reason: snow keeps people home, "
                   "but a closed Thruway strands drivers at the service area.")
    out.append(f"With {d['best_prep']} bowls, the chance of selling out is {d['p_sell_out']:.0%} and about "
               f"{d['expected_leftover']:.0f} bowls are expected to be thrown away. Reason: that is the average "
               f"over the 1,000 futures.")
    if metrics:
        out.append(f"The model's average error over the last {metrics['val_days']} days was "
                   f"{metrics['val_mae']:.0f} bowls, against {metrics['baseline_mae']:.0f} bowls for simply using "
                   f"last week's sales. Reason: it was checked one day ahead at a time on those days.")
    return out


def fixed_sentence(d: dict, fut_summary: dict) -> str:
    p = fut_summary["percentiles"]
    return (f"Prepare {d['best_prep']} bowls tomorrow: that gives the highest expected profit "
            f"(${d['expected_profit']:,.0f}) across 1,000 simulated tomorrows, where the most likely sales are "
            f"{p['p50']} bowls and the chance of selling out is {d['p_sell_out']:.0%}.")


# --- Gemini ----------------------------------------------------------------------------------
def _api_key() -> str | None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None


def has_key() -> bool:
    return _api_key() is not None


def _is_busy(exc: Exception) -> bool:
    """Busy, rate-limited, unavailable model or timeout: worth trying the next model."""
    from google.genai import errors

    if isinstance(exc, errors.ServerError):
        return True
    if isinstance(exc, errors.ClientError):
        return getattr(exc, "code", None) in (404, 408, 429)
    name = type(exc).__name__.lower()
    return "timeout" in name or "connect" in name


def ask_gemini(fact_list: list[str], models: list[str] = MODELS) -> Explanation:
    key = _api_key()
    if key is None:
        raise RuntimeError("no GEMINI_API_KEY in .env")

    from google import genai
    from google.genai import types

    # v1beta: the plain v1 API rejects system instructions
    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS, api_version="v1beta"))
    prompt = "Facts:\n" + "\n".join(f"- {f}" for f in fact_list)
    config = types.GenerateContentConfig(system_instruction=INSTRUCTIONS, temperature=0.2, max_output_tokens=400)
    tried = []
    for model in models:
        try:
            resp = client.models.generate_content(model=model, contents=prompt, config=config)
            text = (resp.text or "").strip()
            if text:
                return Explanation(text, f"Gemini ({model})")
            tried.append(f"{model}: empty answer")
        except Exception as exc:  # noqa: BLE001
            tried.append(f"{model}: {type(exc).__name__}")
            if not _is_busy(exc):
                break
    raise RuntimeError("; ".join(tried))


def explain(d: dict, scenario: dict, fut_summary: dict, metrics: dict | None = None) -> Explanation:
    """Gemini's words for our numbers, or the fixed sentence if there is no key or Gemini fails."""
    if not has_key():
        return Explanation(fixed_sentence(d, fut_summary), "Fixed sentence: no GEMINI_API_KEY found in .env")
    try:
        return ask_gemini(facts(d, scenario, fut_summary, metrics))
    except Exception as exc:  # noqa: BLE001
        return Explanation(fixed_sentence(d, fut_summary), f"Fixed sentence: Gemini unavailable ({exc})")
