"""
GenAI Real Estate Advisory Agent powered by Groq Cloud API.

Translates ML predictions and exact SHAP feature contributions into a clear,
human-readable investment assessment for buyers and realtors.
"""

import logging
import os
from typing import Any 
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = "openai/gpt-oss-120b"

def _format_drivers(drivers: list[dict[str, Any]], sign: str) -> str:
    """Format SHAP driver dictionaries into readable bullet points for the LLM prompt."""
    if not drivers:
        return "None"
    lines = []
    for d in drivers:
        val_str = f"{d['value']:,.2f}" if d["value"] is not None else "N/A"
        lines.append(f"- {d['feature']} (value={val_str}): {sign}${abs(d['shap_impact']):,.0f}")
    return "\n".join(lines)


def generate_real_estate_advice(
    city: str,
    zipcode: int | str,
    explanation: dict[str, Any],
    language: str = "en",
    model_name: str = DEFAULT_MODEL,
) -> str:
    """
    Generate natural-language real estate valuation report using Groq LLM.
    Includes a resilient fallback if GROQ_API_KEY is absent or API is unreachable.
    """
    pred_price = explanation["predicted_price"]
    base_value = explanation["base_value"]
    pos_text = _format_drivers(explanation.get("top_positive_drivers", []), "+")
    neg_text = _format_drivers(explanation.get("top_negative_drivers", []), "-")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        logger.warning("GROQ_API_KEY is missing or placeholder. Returning deterministic fallback summary.")
        return (
            f"Estimated property value in {city} (ZIP {zipcode}): ${pred_price:,.0f} "
            f"(national market baseline: ${base_value:,.0f}).\n\n"
            f"Key upward price drivers:\n{pos_text}\n\n"
            f"Key downward price drivers:\n{neg_text}"
        )

    lang_instruction = (
        "Відповідай природною, професійною українською мовою."
        if language == "uk"
        else "Respond in clear, professional English."
    )

    prompt = f"""You are a senior US Real Estate Investment Analyst.
A machine learning valuation model (LightGBM) evaluated a property with the following metrics:

- Metropolitan Area: {city}
- Zip Code: {zipcode}
- Predicted Market Price: ${pred_price:,.0f}
- National Market Baseline: ${base_value:,.0f}

Top factors pushing the price UP (SHAP dollar impacts):
{pos_text}

Top factors pulling the price DOWN (SHAP dollar impacts):
{neg_text}

Feature glossary (for accurate interpretation):
- year: market observation year (NOT building construction year)
- median_ppsf / median_list_ppsf: median price per square foot ($)
- school / park / restaurant / bank: count of nearby amenities in the zip code
- Median_Home_Value / Median_Rent / Per_Capita_Income: census neighborhood benchmarks
- city_full_encoded: overall metropolitan area price tier
- zipcode_freq: market activity / transaction frequency in this zip code

Task: Write a concise 2-3 paragraph analytical summary for a buyer/investor:
1. Explain how the predicted price compares to the baseline and what the key drivers mean in real estate terms (avoid raw variable jargon like 'city_full_encoded' — translate them into plain concepts like 'local metro price level' or 'census median home value').
2. Give a brief practical takeaway for a buyer or investor.
{lang_instruction}
"""

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are an objective, data-driven real estate analyst."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=1200,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.error(f"Groq API call failed: {exc}")
        return (
            f"Estimated property value in {city} (ZIP {zipcode}): ${pred_price:,.0f}.\n"
            f"(AI advisory summary is temporarily unavailable: {exc})"
        )


if __name__ == "__main__":
    # End-to-end smoke test: Raw Holdout Row -> Predict -> SHAP -> Groq AI Advice
    import pandas as pd
    from src.config import RAW_DATA_DIR
    from src.inference_pipeline.explain import explain_prediction

    sample_row = pd.read_parquet(RAW_DATA_DIR / "holdout.parquet").head(1)
    city = str(sample_row["city_full"].iloc[0])
    zipcode = str(sample_row["zipcode"].iloc[0])

    exp = explain_prediction(sample_row, top_k=5)
    advice = generate_real_estate_advice(city=city, zipcode=zipcode, explanation=exp, language="en")

    print("\n" + "=" * 60)
    print(f"🏠 PROPERTY REPORT: {city} (ZIP: {zipcode})")
    print(f"💰 Predicted Price: ${exp['predicted_price']:,.2f}")
    print("=" * 60)
    print(advice)
    print("=" * 60)