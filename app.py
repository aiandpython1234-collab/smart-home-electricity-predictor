
import streamlit as st
import pandas as pd
import joblib
import json
import os

# Website configuration
st.set_page_config(
    page_title="Smart Home Electricity Predictor",
    page_icon="⚡",
    layout="centered"
)

# Load AI model and information
@st.cache_resource
def load_model():
    model = joblib.load("house_energy_model.pkl")

    with open("energy_info.json", "r") as file:
        info = json.load(file)

    return model, info

# Main website heading
st.title("⚡ Smart Home Electricity Predictor")

st.write(
    "Predict your home's monthly electricity consumption "
    "using Artificial Intelligence."
)

st.divider()

# Load saved AI model
try:
    model, info = load_model()
except Exception as e:
    st.error("AI model files could not be loaded.")
    st.info(
        "Please make sure house_energy_model.pkl "
        "and energy_info.json are uploaded."
    )
    st.stop()

# Household information
st.header("🏠 Enter Your Home Information")

residents = st.number_input(
    "Number of residents",
    min_value=1,
    max_value=20,
    value=4
)

st.subheader("Electrical Appliances")

ac_count = st.number_input(
    "Number of ACs",
    min_value=0,
    max_value=10,
    value=1
)

fan_count = st.number_input(
    "Number of fans",
    min_value=0,
    max_value=20,
    value=4
)

light_count = st.number_input(
    "Number of lights",
    min_value=0,
    max_value=50,
    value=6
)

fridge_count = st.number_input(
    "Number of refrigerators",
    min_value=1,
    max_value=5,
    value=1
)

washing_machine = st.selectbox(
    "Do you have a washing machine?",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

st.subheader("Daily Usage Hours")

ac_hours = st.slider(
    "AC usage hours per day",
    0.0, 12.0, 6.0
)

fan_hours = st.slider(
    "Fan usage hours per day",
    1.0, 20.0, 10.0
)

light_hours = st.slider(
    "Light usage hours per day",
    1.0, 12.0, 6.0
)

fridge_hours = st.slider(
    "Refrigerator usage hours per day",
    20.0, 24.0, 24.0
)

washing_hours = st.slider(
    "Washing machine usage hours per day",
    0.0, 2.0, 1.0
)

st.divider()

# Electricity tariff
st.header("💰 Electricity Bill Estimator")

tariff = st.number_input(
    "Your electricity rate (PKR per unit)",
    min_value=0.0,
    value=60.0,
    step=1.0
)

st.caption(
    "Enter your own per-unit rate. Rs. 60 is only an "
    "example, not an official electricity tariff."
)

# Prediction button
if st.button("⚡ Predict My Electricity Consumption",
             use_container_width=True):

    # Prepare input in the same order used during training
    input_data = pd.DataFrame([{
        "residents": residents,
        "ac_count": ac_count,
        "fan_count": fan_count,
        "light_count": light_count,
        "fridge_count": fridge_count,
        "washing_machine": washing_machine,
        "ac_hours": ac_hours,
        "fan_hours": fan_hours,
        "light_hours": light_hours,
        "fridge_hours": fridge_hours,
        "washing_hours": washing_hours
    }])

    # Predict monthly electricity
    prediction = model.predict(input_data)[0]

    # Avoid negative results
    prediction = max(0, float(prediction))

    # Calculate estimated bill
    estimated_bill = prediction * tariff

    st.success("Electricity prediction completed!")

    st.subheader("📊 Your Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Monthly Electricity",
            f"{prediction:.2f} kWh"
        )

    with col2:
        st.metric(
            "Estimated Monthly Bill",
            f"Rs. {estimated_bill:,.2f}"
        )

    st.info(
        "This is an educational estimate. Actual bills can "
        "differ due to electricity tariffs, taxes, fixed charges "
        "and real appliance usage."
    )

    # Show input summary
    st.subheader("Your Home Information")

    st.dataframe(
        input_data,
        use_container_width=True
    )

    st.caption(
        "Predictions use a model trained on simulated household data. "
        "Real-world accuracy requires real smart-meter readings."
    )

# Footer
st.divider()

st.caption(
    "Smart Home Electricity Predictor | AI Machine Learning Project"
)
