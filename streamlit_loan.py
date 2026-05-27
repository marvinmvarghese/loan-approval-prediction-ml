import streamlit as st
import numpy as np
import pickle

# Load trained model
with open("model_loan.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Loan Approval Prediction App")

# --- User Inputs ---
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
applicant_income = st.number_input("Applicant Income", min_value=0)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Amount Term", min_value=0)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# --- Predict Button ---
if st.button("Predict Loan Status"):
    # Manual encoding of inputs (must match training encodings)
    gender_val = 1 if gender == "Male" else 0
    married_val = 1 if married == "Yes" else 0
    dependents_val = {"0": 0, "1": 1, "2": 2, "3+": 3}[dependents]
    education_val = 1 if education == "Graduate" else 0
    self_emp_val = 1 if self_employed == "Yes" else 0
    property_val = {"Rural": 0, "Semiurban": 1, "Urban": 2}[property_area]

    # Final input array
    input_data = np.array([[
        gender_val, married_val, dependents_val, education_val,
        self_emp_val, applicant_income, coapplicant_income,
        loan_amount, loan_term, credit_history, property_val
    ]])

    # Predict
    prediction = model.predict(input_data)
    result = "Y" if prediction[0] == 1 else "N"
    st.success(f" Loan Status Prediction: {result}")
