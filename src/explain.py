"""Explain tomorrow's numbers for the shop owner, in plain words.

Uses the Gemini API (free tier) when GEMINI_API_KEY is set in .env; otherwise a fixed sentence.
The numbers always come from our model. Gemini only puts them into words.
Free-tier note: Google may use what you send to improve its products. This data is synthetic;
for a real shop's data, use a paid tier or a local model.
"""
import os

from dotenv import load_dotenv

load_dotenv()
DEFAULT_MODEL = "gemini-flash-latest"


def facts(sim, decision):
    k = sim["by_kind"]
    lines = [
        f"Tomorrow: {sim['date']}. Chance of snow after tonight's news: {sim['p_snow']:.0%}.",
        f"1,000 simulated tomorrows: P10 {sim['p10']}, P50 {sim['p50']}, P90 {sim['p90']} bowls.",
        *(f"{name}: {v['share']:.0%} of futures, about {v['mean']} bowls." for name, v in k.items()),
        f"Recommended prep: {decision['prep']} bowls (expected profit ${decision['expected_profit']:,}, "
        f"sold out in {decision['sold_out_chance']:.0%} of futures, about {decision['leftover']} left over on average).",
        f"Prepping only the middle value ({decision['if_prep_median']['prep']}) would earn "
        f"${decision['if_prep_median']['expected_profit']:,} on average.",
        "Prep list: " + ", ".join(f"{n} {a}" for n, a in decision["actions"].items()) + ".",
    ]
    return "\n".join(lines)


def template(sim, decision):
    return (f"Prepare {decision['prep']} bowls for {sim['date']}. Most likely sales are around {sim['p50']}, "
            f"but if the snow closes the road, stranded drivers push it toward {sim['p90']}. "
            f"Preparing {decision['prep']} instead of {decision['if_prep_median']['prep']} costs a few leftovers "
            f"but earns more on average. Plan for {decision['actions']['Cooks on shift']} cooks.")


PROMPT = """You help the owner of a ramen shop at a highway rest stop. Explain tomorrow's plan in 3 short
sentences a busy owner reads in 10 seconds. Use only these numbers; do not invent any.

{facts}"""


def explain(sim, decision):
    """Returns (text, source). source is the model name, or 'template' when there is no key or the call fails."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return template(sim, decision), "template"
    try:
        from google import genai
        model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        client = genai.Client(api_key=key)
        reply = client.models.generate_content(model=model, contents=PROMPT.format(facts=facts(sim, decision)))
        return reply.text.strip(), model
    except Exception as e:                       # no network, quota, wrong model name: keep the app working
        return template(sim, decision) + f"\n\n(Gemini not used: {type(e).__name__})", "template"


if __name__ == "__main__":
    import json
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "outputs"
    sim, dec = (json.loads((out / f).read_text()) for f in ("simulation.json", "decision.json"))
    text, source = explain(sim, dec)
    print(f"[{source}]\n{text}")
