import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "tourism_purchase_model_v1.joblib")
model = joblib.load(model_path)

st.title("Toursim Purchase Prediction App")
st.write("""
This application predicts whether a customer is likely to purchase the Wellness Tourism Package.
""")
st.write("Enter the customer details below to get a prediction.")

Age = st.number_input("Age", 18, 100, 35)

CityTier = st.selectbox("City Tier", [1, 2, 3])

Occupation = st.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])

Gender = st.selectbox("Gender", ["Male", "Female"])

NumberOfPersonVisiting = st.number_input("Number of Persons Visiting", 1, 20, 2)

PreferredPropertyStar = st.selectbox("Preferred Property Star", [3, 4, 5])

MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

NumberOfTrips = st.number_input("Number of Trips", 0, 30, 2)

Passport = st.selectbox("Passport", [0, 1])

OwnCar = st.selectbox("Own Car", [0, 1])

NumberOfChildrenVisiting = st.number_input("Number of Children Visiting", 0, 15, 0)

Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

MonthlyIncome = st.number_input("Monthly Income", 0.0, 10000000.0, 25000.0)

input_data = pd.DataFrame([{
"Age": Age,
"CityTier": CityTier,
"NumberOfPersonVisiting": NumberOfPersonVisiting,
"PreferredPropertyStar": PreferredPropertyStar,
"NumberOfTrips": NumberOfTrips,
"Passport": Passport,
"OwnCar": OwnCar,
"NumberOfChildrenVisiting": NumberOfChildrenVisiting,
"MonthlyIncome": MonthlyIncome,
"Occupation": Occupation,
"Gender": Gender,
"MaritalStatus": MaritalStatus,
"Designation": Designation

}])

if st.button("Predict Purchase"):
    prediction = model.predict(input_data)[0]
    result = "Customer is Likely to Purchase" if prediction == 1 else "Customer is Not Likely to Purchase"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
