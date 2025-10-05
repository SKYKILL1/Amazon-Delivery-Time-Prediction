import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, time
from math import radians, cos, sin, asin, sqrt

# ===============================
# Load Model & Encoders
# ===============================
stack_model = joblib.load("stacking_ensemble_model_.pkl")
encoders = joblib.load("encoders.pkl")

# ===============================
# Utility Functions
# ===============================

# Haversine formula to calculate distance
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 6371 * 2 * asin(sqrt(a))

# Feature engineering
def engineer_features(data):
    # Distance
    data["distance_km"] = haversine(
        data["Store_Latitude"], data["Store_Longitude"],
        data["Drop_Latitude"], data["Drop_Longitude"]
    )
    
    # Order datetime
    order_datetime = datetime.combine(data["Order_Date"], data["Order_Time"])
    pickup_datetime = datetime.combine(data["Order_Date"], data["Pickup_Time"])
    
    data["order_hour"] = order_datetime.hour
    data["order_dayofweek"] = order_datetime.weekday()
    
    # Prep time
    data["prep_time"] = (pickup_datetime - order_datetime).total_seconds() / 60
    
    # Peak / Weekend
    data["is_peak"] = int(data["order_hour"] in [9,10,11,14,15,18,19,20])
    data["is_weekend"] = int(data["order_dayofweek"] >= 5)
    
    # Cyclical encodings
    data["orderhour_sin"] = np.sin(2 * np.pi * data["order_hour"] / 24)
    data["orderhour_cos"] = np.cos(2 * np.pi * data["order_hour"] / 24)
    data["orderdayofweek_sin"] = np.sin(2 * np.pi * data["order_dayofweek"] / 7)
    data["orderdayofweek_cos"] = np.cos(2 * np.pi * data["order_dayofweek"] / 7)
    
    # Interaction features
    data["distance_peak"] = data["distance_km"] * data["is_peak"]
    data["traffic_distance"] = data["distance_km"] * data["Traffic_enc"]
    data["weekend_peak"] = data["is_weekend"] * data["is_peak"]

    # Final features list
    features = [
        "distance_km","Agent_Age","Agent_Rating","distance_peak","traffic_distance",
        "weekend_peak","order_hour","order_dayofweek","prep_time",
        "orderhour_sin","orderhour_cos","orderdayofweek_sin","orderdayofweek_cos",
        "is_peak","is_weekend","Weather_enc","Traffic_enc","Vehicle_enc","Area_enc","Category_enc"
    ]
    return pd.DataFrame([data])[features]

# ===============================
# Streamlit App UI
# ===============================
st.set_page_config(page_title="🚚 Delivery Time Predictor", layout="centered")

st.title("🚚 Amazon Delivery Time Prediction")
st.markdown("""
This app predicts **delivery time (in minutes)** based on order details, agent info, and environmental conditions.  
Fill in the details below and click **Predict**.
""")

# Inputs
order_id = st.text_input("Order ID", "ORD12345")
agent_age = st.slider("Agent Age", 18, 60, 30)
agent_rating = st.slider("Agent Rating", 1.0, 5.0, 4.5, step=0.1)

col1, col2 = st.columns(2)
with col1:
    store_lat = st.number_input("Store Latitude", value=28.7041)
    store_lon = st.number_input("Store Longitude", value=77.1025)
with col2:
    drop_lat = st.number_input("Drop Latitude", value=28.5355)
    drop_lon = st.number_input("Drop Longitude", value=77.3910)

order_date = st.date_input("Order Date", datetime.today())
order_time = st.time_input("Order Time", time(12,30))
pickup_time = st.time_input("Pickup Time", time(12,50))

weather = st.selectbox("Weather", encoders["Weather"].classes_)
traffic = st.selectbox("Traffic", encoders["Traffic"].classes_)
vehicle = st.selectbox("Vehicle", encoders["Vehicle"].classes_)
area = st.selectbox("Area", encoders["Area"].classes_)
category = st.selectbox("Category", encoders["Category"].classes_)

# Encode categorical
weather_enc = encoders["Weather"].transform([weather])[0]
traffic_enc = encoders["Traffic"].transform([traffic])[0]
vehicle_enc = encoders["Vehicle"].transform([vehicle])[0]
area_enc = encoders["Area"].transform([area])[0]
category_enc = encoders["Category"].transform([category])[0]

# Prepare input dict
input_data = {
    "Order_ID": order_id,
    "Agent_Age": agent_age,
    "Agent_Rating": agent_rating,
    "Store_Latitude": store_lat,
    "Store_Longitude": store_lon,
    "Drop_Latitude": drop_lat,
    "Drop_Longitude": drop_lon,
    "Order_Date": order_date,
    "Order_Time": order_time,
    "Pickup_Time": pickup_time,
    "Weather_enc": weather_enc,
    "Traffic_enc": traffic_enc,
    "Vehicle_enc": vehicle_enc,
    "Area_enc": area_enc,
    "Category_enc": category_enc
}

# Predict button
if st.button("🔮 Predict Delivery Time"):
    features_df = engineer_features(input_data)
    prediction = stack_model.predict(features_df)[0]
    
    st.success(f"⏱️ Estimated Delivery Time: **{prediction:.2f} minutes**")

    st.markdown("### 📊 Input Summary")
    st.dataframe(pd.DataFrame([input_data]))

    st.markdown("### 🔎 Engineered Features Used for Prediction")
    st.dataframe(features_df)

# Footer
st.markdown("---")
st.markdown("Made using Streamlit")
