import streamlit as st
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

st.title("📈 Sales Forecasting App")
st.write("Upload a CSV file with 'Date' and 'Sales' columns to forecast the next 5 months.")

# Step 1: Upload CSV file
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    # Ensure correct column names
    if "Date" in data.columns and "Sales" in data.columns:
        data['Date'] = pd.to_datetime(data['Date'])
        data = data.rename(columns={"Date": "ds", "Sales": "y"})

        # Step 2: Train Prophet model
        model = Prophet()
        model.fit(data)

        # Step 3: Predict next 5 months
        future = model.make_future_dataframe(periods=5, freq='M')
        forecast = model.predict(future)

        # Step 4: Plot forecast
        fig1 = model.plot(forecast)
        st.pyplot(fig1)

        # Step 5: Show forecasted values only for future
        st.subheader("Forecasted Sales for Next 5 Months")
        future_forecast = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5)
        st.write(future_forecast)

    else:
        st.error("❌ CSV must have 'Date' and 'Sales' columns!")
else:
    st.info("Please upload a CSV file to forecast sales.")
