"""Explain tomorrow's numbers for the shop owner, in plain words.

Uses the Gemini API (free tier) when GEMINI_API_KEY is set in .env; otherwise a fixed sentence.
The numbers always come from our model. Gemini only puts them into words.
Free-tier note: Google may use what you send to improve its products. This data is synthetic;
for a real shop's data, use a paid tier or a local model.
"""
import os

from dotenv import load_dotenv

load_dotenv()
DEFAULT_MODEL = "gemini-2.5-flash-lite"           # fast and on the free tier
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-flash-lite-latest"]   # tried if the first one fails


def facts(sim, decision):
    k = sim["by_kind"]
    why = {"No snow": "a normal day", "Snow, road open": "fewer people drive in the snow",
           "Snow, road closed": "stranded drivers stop to eat"}
    lines = [
        f"Tomorrow is {sim['date']}. Tonight's news gives a {sim['p_snow']:.0%} chance of snow.",
        f"Most likely sales: about {sim['p50']} bowls. A slow day: {sim['p10']}. A busy day: {sim['p90']}.",
        *(f"If {name.lower()} ({v['share']:.0%} chance): about {v['mean']} bowls, because {why[name]}."
          for name, v in k.items()),
        f"Recommended prep: {decision['prep']} bowls. Average profit ${decision['expected_profit']:,}; "
        f"runs out on {decision['sold_out_chance']:.0%} of days like this.",
        f"Preparing only the most likely number ({decision['if_prep_median']['prep']}) would earn "
        f"${decision['if_prep_median']['expected_profit']:,} on average, because running out loses a $9 sale "
        f"while a leftover bowl wastes only $3.",
        f"Cooks on shift: {decision['actions']['Cooks on shift']}.",
    ]
    return "\n".join(lines)


def template(sim, decision):
    return (f"Prepare {decision['prep']} bowls for {sim['date']}. Most likely sales are around {sim['p50']}, "
            f"but if the snow closes the road, stranded drivers push it toward {sim['p90']}. "
            f"Preparing {decision['prep']} instead of {decision['if_prep_median']['prep']} costs a few leftovers "
            f"but earns more on average. Plan for {decision['actions']['Cooks on shift']} cooks.")


PROMPT = """You help the owner of a ramen shop at a highway rest stop. Explain tomorrow's plan in 3 short
sentences a busy owner reads in 10 seconds. Say how many bowls to prepare, why it is more than the most likely
number, and what to watch for. Write for a shop owner, not a statistician: no words like P10, P90, median,
quantile or simulation. Use only these numbers; do not invent any.

{facts}"""


def explain(sim, decision):
    """Returns (text, source). source is the model name, or 'template' when there is no key or the call fails."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return template(sim, decision), "template"
    import time
    from google import genai
    client = genai.Client(api_key=key, http_options=genai.types.HttpOptions(timeout=30_000))  # 30 s
    chosen = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    error = None
    for model in [chosen, chosen] + [m for m in FALLBACK_MODELS if m != chosen]:  # retry once, then others
        try:
            reply = client.models.generate_content(model=model, contents=PROMPT.format(facts=facts(sim, decision)))
            return reply.text.strip(), model
        except Exception as e:                   # busy, quota, retired model name: keep the app working
            error = e
            time.sleep(2)
    return template(sim, decision) + f"\n\n(Gemini not used: {type(error).__name__})", "template"


if __name__ == "__main__":
    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "outputs"
    sim, dec = (json.loads((out / f).read_text()) for f in ("simulation.json", "decision.json"))
    text, source = explain(sim, dec)
    print(f"[{source}]\n{text}")
