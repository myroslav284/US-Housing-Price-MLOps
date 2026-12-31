"""
Streamlit Dashboard for US Housing Price MLOps System.

Connects to the FastAPI backend (/explain) to display:
- Interactive property & market input controls
- Predicted price vs national market baseline
- Geographic map of the selected US metropolitan area
- SHAP dollar-impact waterfall/bar chart
- GenAI Real Estate Advisory report (Groq LLM)
"""

import os
from datetime import date
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(
    page_title="US Housing Price MLOps",
    page_icon="🏠",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

METROS = sorted([
    "Atlanta-Sandy Springs-Alpharetta", "Austin-Round Rock-Georgetown",
    "Baltimore-Columbia-Towson", "Boston-Cambridge-Newton",
    "Charlotte-Concord-Gastonia", "Chicago-Naperville-Elgin",
    "Cincinnati", "DC_Metro", "Dallas-Fort Worth-Arlington",
    "Denver-Aurora-Lakewood", "Detroit-Warren-Dearborn",
    "Houston-The Woodlands-Sugar Land", "Las Vegas-Henderson-Paradise",
    "Los Angeles-Long Beach-Anaheim", "Miami-Fort Lauderdale-Pompano Beach",
    "Minneapolis-St. Paul-Bloomington", "New York-Newark-Jersey City",
    "Orlando-Kissimmee-Sanford", "Philadelphia-Camden-Wilmington",
    "Phoenix-Mesa-Chandler", "Pittsburgh", "Portland-Vancouver-Hillsboro",
    "Riverside-San Bernardino-Ontario", "Sacramento-Roseville-Folsom",
    "San Antonio-New Braunfels", "San Diego-Chula Vista-Carlsbad",
    "San Francisco-Oakland-Berkeley", "Seattle-Tacoma-Bellevue",
    "St. Louis", "Tampa-St. Petersburg-Clearwater",
])


@st.cache_data
def load_city_coordinates() -> pd.DataFrame:
    """Load deduplicated primary city lat/lng from uscities.csv for map display."""
    cities_path = os.path.join("data", "raw", "uscities.csv")
    if not os.path.exists(cities_path):
        return pd.DataFrame(columns=["primary_city", "lat", "lng"])
    df = pd.read_csv(cities_path)
    return (
        df.sort_values("population", ascending=False)
        .drop_duplicates("city")[["city", "lat", "lng"]]
        .rename(columns={"city": "primary_city"})
    )


def get_metro_coords(city_full: str, coords_df: pd.DataFrame) -> tuple[float, float] | None:
    """Resolve lat/lng for a metropolitan area name."""
    primary = "Washington" if city_full == "DC_Metro" else city_full.split("-")[0].strip()
    match = coords_df[coords_df["primary_city"] == primary]
    if match.empty:
        return None
    return float(match["lat"].iloc[0]), float(match["lng"].iloc[0])


# =====================================================================
# Header
# =====================================================================
st.title("🏠 US Housing Price Valuation & GenAI Advisor")
st.markdown(
    "End-to-end MLOps system powered by **LightGBM (Optuna-tuned)**, **SHAP**, **FastAPI**, and **Groq LLM**."
)

# =====================================================================
# Sidebar Inputs
# =====================================================================
with st.sidebar:
    st.header("📍 Location & Date")
    city_full = st.selectbox(
        "Metropolitan Area",
        METROS,
        index=METROS.index("Orlando-Kissimmee-Sanford"),
    )
    zipcode = st.number_input("ZIP Code", min_value=501, max_value=99950, value=32771, step=1)
    obs_date = st.date_input("Observation Date", value=date(2022, 6, 30))

    st.header("📈 Market Indicators")
    median_list_price = st.number_input("Median List Price ($)", min_value=10_000.0, value=349_999.0, step=5_000.0)
    median_ppsf = st.number_input("Median Sold Price / SqFt ($)", min_value=10.0, value=189.87, step=5.0)
    median_list_ppsf = st.number_input("Median List Price / SqFt ($)", min_value=10.0, value=195.53, step=5.0)
    homes_sold = st.number_input("Homes Sold (Monthly)", min_value=0.0, value=282.0, step=10.0)
    median_dom = st.number_input("Median Days on Market", min_value=0.0, value=24.0, step=1.0)

    st.header("🏘️ Neighborhood & Census")
    school = st.number_input("Nearby Schools", min_value=0.0, value=18.0, step=1.0)
    park = st.number_input("Nearby Parks", min_value=0.0, value=56.0, step=1.0)
    total_pop = st.number_input("Total Population", min_value=0.0, value=57_074.0, step=1_000.0)
    median_home_val = st.number_input("Census Median Home Value ($)", min_value=0.0, value=261_800.0, step=5_000.0)
    per_capita_income = st.number_input("Per Capita Income ($)", min_value=0.0, value=33_896.0, step=1_000.0)

    language = st.radio("AI Advisor Language", options=["en", "uk"], horizontal=True)
    predict_btn = st.button("🚀 Evaluate & Explain", type="primary", use_container_width=True)

# =====================================================================
# Main Content Area
# =====================================================================
coords_df = load_city_coordinates()
coords = get_metro_coords(city_full, coords_df)

if predict_btn:
    payload = {
        "date": obs_date.strftime("%Y-%m-%d"),
        "city_full": city_full,
        "zipcode": int(zipcode),
        "median_list_price": float(median_list_price),
        "median_ppsf": float(median_ppsf),
        "median_list_ppsf": float(median_list_ppsf),
        "homes_sold": float(homes_sold),
        "median_dom": float(median_dom),
        "school": float(school),
        "park": float(park),
        "Total_Population": float(total_pop),
        "Median_Home_Value": float(median_home_val),
        "Per_Capita_Income": float(per_capita_income),
    }

    with st.spinner("Running LightGBM inference, SHAP explainer, and Groq AI Advisor..."):
        try:
            resp = requests.post(
                f"{API_URL}/explain",
                params={"language": language},
                json=payload,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.RequestException as exc:
            st.error(f"Failed to connect to FastAPI backend at `{API_URL}`: {exc}")
            st.info("Make sure FastAPI is running: `.venv\\Scripts\\uvicorn src.api.main:app --port 8000`")
            st.stop()

    pred_price = data["predicted_price"]
    base_val = data["base_value"]
    diff = pred_price - base_val
    diff_pct = (diff / base_val) * 100

    # Top KPI Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Predicted Market Price", f"${pred_price:,.0f}")
    col2.metric("📊 National Baseline", f"${base_val:,.0f}")
    col3.metric("⚖️ vs National Baseline", f"${diff:+,.0f}", f"{diff_pct:+.1f}%")

    st.divider()

    # Left: SHAP Bar Chart | Right: Map
    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.subheader("🔍 Key Price Drivers (SHAP Dollar Impact)")
        drivers = data["top_positive_drivers"] + data["top_negative_drivers"]
        if drivers:
            shap_df = pd.DataFrame(drivers)
            shap_df["Direction"] = shap_df["shap_impact"].apply(
                lambda x: "Pushes Price UP" if x > 0 else "Pulls Price DOWN"
            )
            shap_df = shap_df.sort_values("shap_impact", ascending=True)

            fig = px.bar(
                shap_df,
                x="shap_impact",
                y="feature",
                orientation="h",
                color="Direction",
                color_discrete_map={
                    "Pushes Price UP": "#2ecc71",
                    "Pulls Price DOWN": "#e74c3c",
                },
                labels={"shap_impact": "Impact on Price ($)", "feature": "Feature"},
                text=shap_df["shap_impact"].apply(lambda x: f"${x:+,.0f}"),
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=400, margin=dict(l=10, r=40, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with right_col:
        st.subheader(f"🗺️ Location: {city_full}")
        if coords is not None:
            map_df = pd.DataFrame({"lat": [coords[0]], "lon": [coords[1]]})
            st.map(map_df, zoom=7)
        else:
            st.info("Coordinates preview unavailable.")

    # Bottom: Groq AI Advisory Card
    st.divider()
    st.subheader("🤖 GenAI Investment Advisor Report")
    st.info(data["ai_advice"])

else:
    st.info("👈 Adjust property & market parameters on the left sidebar and click **Evaluate & Explain**.")
    if coords is not None:
        st.map(pd.DataFrame({"lat": [coords[0]], "lon": [coords[1]]}), zoom=4)