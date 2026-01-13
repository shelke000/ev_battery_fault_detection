import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page config
st.set_page_config(
    page_title="EV Battery Fault Detection",
    layout="centered"
)

st.title("🔋 EV Battery Fault Detection System")
st.subheader("Dataset-based Fault Prediction using Trained ML Model")

st.markdown("---")

# Load trained artifacts
model = joblib.load("ev_battery_fault_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Required features (MUST MATCH TRAINING)
FEATURES = [
    "Voltage (V)",
    "Current (A)",
    "Temperature (°C)",
    "Motor Speed (RPM)",
    "Hall Code",
    "Estimated SOC (%)",
    "Ground Truth SOC (%)",
    "Residual (%)"
]

# File upload
uploaded_file = st.file_uploader(
    "EV_Battery_Fault_Diagnosis_Dropped",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")
    st.write("📊 Dataset Preview", df.head())

    # Check if all required features exist
    missing_cols = [col for col in FEATURES if col not in df.columns]

    if missing_cols:
        st.error(f"❌ Missing required columns: {missing_cols}")
    else:
        st.markdown("---")
        st.header("🔍 Running Fault Prediction")

        # Extract features
        X = df[FEATURES]

        # Scale features
        X_scaled = scaler.transform(X)

        # Predict
        y_pred_encoded = model.predict(X_scaled)
        y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

        # Add predictions to dataframe
        df["Predicted Fault"] = y_pred_labels

        st.success("✅ Prediction completed!")
        st.write("📄 Prediction Results", df.head(10))

        # Download option
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Results",
            data=csv,
            file_name="battery_fault_predictions.csv",
            mime="text/csv"
        )

else:
    st.info("Please upload the CSV file used for training or same-format dataset.")
