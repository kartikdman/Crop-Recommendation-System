import pandas as pd
import joblib
import streamlit as st

# Load your scaler and model
scaler = joblib.load("scaler.pkl")
model = joblib.load("optimized_crop_model.pkl")


st.title("Crop Prediction App")

# Collect inputs from user
temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, step=0.1)
humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, step=0.1)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=1000.0, step=0.1)
ph = st.number_input("pH", min_value=0.0, max_value=14.0, step=0.1)

if st.button("Predict Crop"):
    # Create a DataFrame from user input
    input_data = pd.DataFrame({
        "Temperature": [temperature],
        "Humidity": [humidity],
        "Rainfall": [rainfall],
        "pH": [ph]
    })

    # Get the columns the scaler was trained on
    training_columns = scaler.feature_names_in_

    # Create a DataFrame with the same columns as training
    final_input = pd.DataFrame(0, index=[0], columns=training_columns)

    # Fill in only the columns we have (others remain 0)
    for col in input_data.columns:
        if col in final_input.columns:
            final_input[col] = input_data[col].values

    # Scale the final input safely
    final_input_scaled = scaler.transform(final_input)

    # Make prediction
    prediction = model.predict(final_input_scaled)

    st.success(f"The predicted crop is: {prediction[0]}")


st.markdown("---")
st.markdown("Developed with ❤️ by **Kartik Dhiman**")
