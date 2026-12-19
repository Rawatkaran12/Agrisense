"""Agrisense web app. Run with:  streamlit run app/streamlit_app.py"""
import json
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from climate import SEASONS, STATE_NAMES, STATES, ClimateError, climate_for_city, climate_for_state  # noqa: E402
from explain import explain, typical_ranges  # noqa: E402
from predict import load_model, recommend  # noqa: E402
from weather import WeatherError, get_current_weather  # noqa: E402

MODELS = ROOT / "models"
PLACEHOLDER = "Select a state or union territory"
OTHER = "Other place (type a city)"

# Slider limits (the model was trained on values inside these ranges).
LIMITS = {"temperature": (5.0, 45.0), "humidity": (10.0, 100.0), "rainfall": (15.0, 300.0)}

st.set_page_config(page_title="Agrisense", page_icon="🌾", layout="centered")
st.title("🌾 Agrisense")
st.caption("Crop recommendation from soil and weather conditions")


# ---------------------------------------------------------------- cached helpers
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_climate(state, city, months):
    """Climate lookups are cached for a day, so repeating a search does not call the web again."""
    if state == OTHER:
        return climate_for_city(city, list(months))
    return climate_for_state(state, list(months), city=city or None)


@st.cache_data(show_spinner=False)
def get_ranges():
    try:
        return typical_ranges()
    except (FileNotFoundError, OSError):
        return None


def get_weather_key():
    """API key from the environment or Streamlit secrets (never hardcode it)."""
    key = os.getenv("OPENWEATHER_API_KEY")
    if key:
        return key
    try:
        return st.secrets["OPENWEATHER_API_KEY"]
    except Exception:
        return None


def clamp(value, low, high):
    return float(min(max(value, low), high))


def apply_climate(data):
    """Put fetched climate values into the sliders; return notices for any clamped value."""
    notes = []
    for key, label in (("temperature", "Temperature"), ("humidity", "Humidity"), ("rainfall", "Rainfall")):
        lo, hi = LIMITS[key]
        raw = float(data[key])
        val = clamp(raw, lo, hi)
        if val != raw:
            notes.append(f"{label} {raw:.1f} is outside the range the model knows ({lo:g} to {hi:g}); it was set to {val:g}.")
        st.session_state[key] = val
    return notes


try:
    model, features = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.session_state.setdefault("temperature", 24.0)
st.session_state.setdefault("humidity", 80.0)
st.session_state.setdefault("rainfall", 200.0)

tab_rec, tab_perf, tab_about = st.tabs(["🌾 Recommend", "📊 Model performance", "ℹ️ About"])

# ================================================================== RECOMMEND
with tab_rec:
    st.subheader("📍 Location and season")
    st.caption("Fills temperature, humidity and rainfall from NASA POWER climate data (free, no API key).")
    c1, c2 = st.columns(2)
    with c1:
        state = st.selectbox("State / union territory", [PLACEHOLDER] + STATE_NAMES + [OTHER], key="state")
    with c2:
        city_label = "City (type it)" if state == OTHER else "City or district (optional)"
        city = st.text_input(
            city_label,
            placeholder="e.g. Ludhiana" if state != OTHER else "e.g. Lucknow,IN",
            help="Leave empty to use the state capital as a representative point. "
                 "A city or district gives more accurate local climate.",
            key="city",
        )
    season_name = st.selectbox("Growing season", list(SEASONS), key="season")

    if st.button("Get seasonal climate"):
        st.session_state.pop("climate_info", None)
        if state == PLACEHOLDER:
            st.error("Please choose a state or union territory, or pick 'Other place' and type a city.")
        elif state == OTHER and not city.strip():
            st.error("Please type a city name, for example Lucknow,IN.")
        else:
            try:
                with st.spinner("Fetching climate data from NASA POWER..."):
                    data = cached_climate(state, city.strip(), tuple(SEASONS[season_name]))
                notes = apply_climate(data)
                st.session_state["climate_info"] = {"data": data, "season": season_name, "notes": notes}
            except ClimateError as err:
                st.error(str(err))

    info = st.session_state.get("climate_info")
    if info:
        d = info["data"]
        st.success(
            f"Found: **{d['place']}** ({d['latitude']:.2f}, {d['longitude']:.2f}). "
            f"{info['season']} average: {d['temperature']:.1f} °C, {d['humidity']:.0f}% humidity, "
            f"{d['rainfall']:.0f} mm rainfall per month. The sliders below were updated."
        )
        if d.get("basis") == "capital":
            st.info("No city entered, so the state capital is used as a representative point. "
                    "Enter your city or district for more accurate local climate.")
        for n in info["notes"]:
            st.warning(n)
        with st.expander("Monthly values behind the average"):
            st.dataframe(pd.DataFrame(d["monthly"]), hide_index=True)

    with st.expander("Optional: today's weather from OpenWeatherMap (needs an API key)"):
        ow_city = st.text_input("City for today's weather", placeholder="e.g. Lucknow,IN", key="ow_city")
        if st.button("Fetch today's weather"):
            try:
                with st.spinner("Fetching current weather..."):
                    w = get_current_weather(ow_city, api_key=get_weather_key())
                st.session_state["temperature"] = clamp(w["temperature"], *LIMITS["temperature"])
                st.session_state["humidity"] = clamp(w["humidity"], *LIMITS["humidity"])
                st.success(f"{w['city']}, {w['country']}: {w['temperature']:.1f} °C, "
                           f"{w['humidity']:.0f}% humidity, {w['description']}. "
                           "Temperature and humidity were updated; rainfall is not filled from today's weather.")
            except WeatherError as err:
                st.error(str(err))

    st.subheader("Enter your field details")
    st.caption("Soil values (N, P, K, pH) can't come from a weather service. "
               "Use a soil test, for example the Soil Health Card in India.")
    f1, f2 = st.columns(2)
    with f1:
        N = st.number_input("Nitrogen (N)", 0, 200, 90)
        P = st.number_input("Phosphorus (P)", 0, 200, 42)
        K = st.number_input("Potassium (K)", 0, 250, 43)
        ph = st.slider("Soil pH", 3.5, 9.9, 6.5, 0.1)
    with f2:
        temperature = st.slider("Temperature (°C)", *LIMITS["temperature"], step=0.5, key="temperature")
        humidity = st.slider("Humidity (%)", *LIMITS["humidity"], step=1.0, key="humidity")
        rainfall = st.slider(
            "Rainfall (mm per month)", *LIMITS["rainfall"], step=1.0, key="rainfall",
            help="Average monthly rainfall. The training dataset does not state its rainfall period; "
                 "Agrisense treats it as monthly.",
        )

    if st.button("Get recommendation", type="primary"):
        inputs = dict(N=N, P=P, K=K, temperature=temperature, humidity=humidity, ph=ph, rainfall=rainfall)
        results = recommend(inputs, top_k=3, model=model, features=features)
        best_crop, best_p = results[0]
        st.success(f"Recommended crop: **{best_crop.title()}** ({best_p:.0%} confidence)")

        # Top-3 chart: horizontal bars, best first, with percentage labels.
        chart_df = pd.DataFrame({"Crop": [c.title() for c, _ in results], "Confidence": [p for _, p in results]})
        base = alt.Chart(chart_df).encode(
            y=alt.Y("Crop:N", sort="-x", title=None),
            x=alt.X("Confidence:Q", title="Confidence", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
        )
        bars = base.mark_bar(color="#2e7d32")
        labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Confidence:Q", format=".0%"))
        st.altair_chart((bars + labels).properties(height=150), use_container_width=True)

        if best_p < 0.6:
            st.warning("Low confidence: these conditions sit between crops. "
                       "Consider a local soil test and advice from an agriculture officer.")

        # Why this crop: compare each input with the crop's typical range.
        ranges = get_ranges()
        if ranges and best_crop in ranges:
            rows, inside = explain(inputs, best_crop, ranges)
            with st.expander(f"Why {best_crop.title()}? How your inputs compare", expanded=True):
                st.write(f"**{inside} of 7** inputs are inside the typical range for {best_crop.title()} "
                         "(the middle 80% of that crop's rows in the training data).")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                outside = [r["Input"] for r in rows if r["Status"] != "Within range"]
                if outside:
                    st.caption("Outside the typical range: " + ", ".join(outside) +
                               ". The model weighs all inputs together, so one value outside the range "
                               "does not rule the crop out.")

# ================================================================== PERFORMANCE
with tab_perf:
    st.subheader("How well does the model work?")
    mpath = MODELS / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text())
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{m['random_forest_test_accuracy']:.2%}")
        b.metric("5-fold CV accuracy", f"{m['random_forest_cv_accuracy']:.2%}")
        c.metric("Macro F1-score", f"{m['random_forest_test_f1_macro']:.2%}")
        st.caption(f"Random Forest, 300 trees. Trained on {m['n_train']:,} rows and tested on "
                   f"{m['n_test']:,} unseen rows.")
    else:
        st.info("Run `python src/train.py` to create the metrics.")

    cmp_csv = MODELS / "model_comparison.csv"
    if cmp_csv.exists():
        st.markdown("**Comparison of models**")
        st.dataframe(pd.read_csv(cmp_csv), hide_index=True, use_container_width=True)
    for fname, title in (("model_comparison.png", "Model comparison chart"),
                         ("confusion_matrix.png", "Confusion matrix (test set)"),
                         ("feature_importance.png", "Feature importance")):
        if (MODELS / fname).exists():
            st.markdown(f"**{title}**")
            st.image(str(MODELS / fname))
    st.caption("These scores come from a clean, balanced dataset. They show how learnable the dataset is "
               "and are not a promise of accuracy on real farms.")

# ================================================================== ABOUT
with tab_about:
    st.subheader("About Agrisense")
    st.markdown(
        """
Agrisense recommends one of 22 crops from soil nutrients (N, P, K), soil pH, temperature,
humidity and rainfall, using a Random Forest trained on the Kaggle Crop Recommendation Dataset.

**Where the numbers come from**
- Temperature, humidity and rainfall: NASA POWER long-term monthly averages for the chosen season.
  A state without a city uses its capital as a representative point.
- Soil values: you enter them from a soil test.
- Place lookup: Open-Meteo geocoding. Today's weather (optional): OpenWeatherMap.

**Things to keep in mind**
- The dataset does not state its rainfall period. Agrisense treats rainfall as average monthly rainfall.
- Climate values are long-term averages, not a forecast for this year.
- The model knows 22 crops only and ignores market price, irrigation, pests and local practice.
        """
    )

st.divider()
st.caption("Agrisense is a decision aid, not a substitute for local agronomy advice.")
