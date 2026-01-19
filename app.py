import streamlit as st
import numpy as np
import joblib
import os

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

# -------------------------------------------------
# Load Model & Scaler (SAFE PATH)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler.pkl")

if not os.path.exists(model_path) or not os.path.exists(scaler_path):
    st.error("❌ Model or Scaler file not found!")
    st.stop()

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# -------------------------------------------------
# App Title
# -------------------------------------------------
st.title("💳 Credit Card Fraud Detection System")
st.write("Enter transaction details to check whether it is **Fraud** or **Not Fraud**")

# -------------------------------------------------
# Inputs (30 features: Time, V1–V28, Amount)
# -------------------------------------------------
st.subheader("📝 Transaction Details")

time = st.number_input("Time", value=0.0)

V_features = []
for i in range(1, 29):
    V_features.append(st.number_input(f"V{i}", value=0.0))

amount = st.number_input("Amount", value=0.0)

# -------------------------------------------------
# Prepare Input
# -------------------------------------------------
input_data = np.array([time] + V_features + [amount]).reshape(1, -1)

# Apply same scaling as training
input_data[0, 0] = scaler.transform([[time]])[0][0]       # Time
input_data[0, -1] = scaler.transform([[amount]])[0][0]   # Amount

# -------------------------------------------------
# Prediction
# -------------------------------------------------
if st.button("🔍 Check Transaction"):
    try:
        fraud_prob = model.predict_proba(input_data)[0][1]

        threshold = 0.3
        prediction = 1 if fraud_prob >= threshold else 0

        st.subheader("📊 Result")
        st.write("Fraud Probability:", round(fraud_prob, 4))

        if prediction == 1:
            st.error("🚨 FRAUD TRANSACTION")
        else:
            st.success("✅ NOT FRAUD")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
