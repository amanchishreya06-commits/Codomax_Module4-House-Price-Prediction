
import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="House Price Prediction")

st.title("🏠 House Price Prediction System")
st.write("Predict house prices using Machine Learning.")

with open("house_price_model.pkl", "rb") as file:
    model = pickle.load(file)

st.subheader("Enter Property Details")

area = st.number_input("Area (sq. ft.)", min_value=100, value=1200)
bedrooms = st.number_input("Bedrooms", min_value=1, value=2)
bathrooms = st.number_input("Bathrooms", min_value=1, value=2)
age = st.number_input("House Age", min_value=0, value=5)

if st.button("Predict Price"):

    input_data = pd.DataFrame(
        [[area, bedrooms, bathrooms, age]],
        columns=["Area", "Bedrooms", "Bathrooms", "Age"]
    )

    result = model.predict(input_data)

    st.success(f"Estimated House Price: ₹{result[0]:,.2f}")
