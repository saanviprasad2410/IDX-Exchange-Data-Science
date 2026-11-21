"""
IDX Exchange — California Home Price Predictor (Week 9)
Author: Saanvi Prasad
"""
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CA Home Price Predictor", page_icon="🏡")


# 1. Load the trained model (only once, then Streamlit keeps it in memory)
@st.cache_resource
def load_bundle():
    folder = os.path.dirname(os.path.abspath(__file__))
    return joblib.load(os.path.join(folder, "app_model.joblib"))


bundle = load_bundle()


# 2. Same prediction steps as in 07_app_model.ipynb
def predict_price(living_area, beds, baths, lot_size, county, city):
    city_group = city if city in bundle["big_cities"] else "Other"
    row = pd.DataFrame([{
        "LivingArea": living_area,
        "BedroomsTotal": beds,
        "BathroomsTotalInteger": baths,
        "LotSizeSquareFeet": lot_size,
        "CountyOrParish": county,
        "CityGroup": city_group,
    }])
    X = pd.get_dummies(row, columns=["CountyOrParish", "CityGroup"], dtype=int)
    X = X.reindex(columns=bundle["columns"], fill_value=0)   # same columns as training
    log_price = bundle["model"].predict(X)[0]
    return float(np.exp(log_price))                           # back from log to dollars


# 3. The page
st.title("🏡 California Home Price Predictor")
st.write("Enter a single-family home's details to get a predicted sale price. "
         "The model was trained on California MLS sales from March 2025 to March 2026.")

col1, col2 = st.columns(2)
with col1:
    living_area = st.number_input("Living area (sq ft)", min_value=300, max_value=20000, value=1800, step=50)
    beds = st.number_input("Bedrooms", min_value=1, max_value=20, value=3, step=1)
    baths = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
    lot_size = st.number_input("Lot size (sq ft)", min_value=100, max_value=4356000, value=6000, step=500)

with col2:
    counties = sorted(bundle["cities_by_county"].keys())
    county = st.selectbox("County", counties, index=counties.index("Los Angeles"))
    city = st.selectbox("City", bundle["cities_by_county"][county])

if st.button("Predict price", type="primary"):
    price = predict_price(living_area, beds, baths, lot_size, county, city)
    error = bundle["mdape"] / 100
    st.metric("Predicted price", f"${price:,.0f}")
    st.write(f"Typical range: **\\${price * (1 - error):,.0f} – \\${price * (1 + error):,.0f}**")
    st.caption(f"On April 2026 test sales, half of the predictions were within ±{bundle['mdape']:.0f}% "
               "of the real price. The model doesn't know the home's condition, views, or upgrades.")
    low, high = bundle["price_range"]
    if price < low or price > high:
        st.warning(f"This prediction is outside the price range the model was trained on "
                   f"(\\${low:,.0f} – \\${high:,.0f}), so it is less reliable.")