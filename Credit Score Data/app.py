import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle

# Load model and preprocessing tools
try:
    model = tf.keras.models.load_model("credit_score_model.h5")
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("label_encoders.pkl", "rb") as f:
        label_encoders = pickle.load(f)
    with open("target_encoder.pkl", "rb") as f:
        target_encoder = pickle.load(f)
except Exception as e:
    st.error(f"Model or preprocessing files could not be loaded: {e}")
    st.stop()

# Page config
st.set_page_config(page_title="Credit Score Classifier", layout="centered")
st.title("💳 Credit Score Classification")
st.write("Fill in the customer information below to predict their credit score category.")

# Input: Month added to make 23 features
month = st.number_input("Month (1–12)", min_value=1, max_value=12, value=6)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
annual_income = st.number_input("Annual Income ($)", value=50000)
monthly_inhand_salary = st.number_input("Monthly Inhand Salary ($)", value=3000)
num_bank_accounts = st.number_input("Number of Bank Accounts", value=3)
num_credit_card = st.number_input("Number of Credit Cards", value=2)
interest_rate = st.number_input("Interest Rate (%)", value=10)
num_of_loan = st.number_input("Number of Loans", value=2)
delay_from_due_date = st.number_input("Avg. Delay from Due Date (days)", value=5)
num_of_delayed_payment = st.number_input("Number of Delayed Payments", value=2)
changed_credit_limit = st.number_input("Changed Credit Limit", value=1000)
num_credit_inquiries = st.number_input("Credit Inquiries", value=2)
outstanding_debt = st.number_input("Outstanding Debt ($)", value=10000)
credit_utilization_ratio = st.number_input("Credit Utilization Ratio", value=0.5)
credit_history_age = st.number_input("Credit History Age (years)", value=5.0)
total_emi_per_month = st.number_input("Total EMI per Month ($)", value=300)
amount_invested_monthly = st.number_input("Amount Invested Monthly ($)", value=200)
monthly_balance = st.number_input("Monthly Balance ($)", value=1500)

# Categorical fields
occupation = st.selectbox("Occupation", label_encoders["Occupation"].classes_)
type_of_loan = st.selectbox("Type of Loan", label_encoders["Type_of_Loan"].classes_)
payment_of_min_amount = st.selectbox("Payment of Min Amount", label_encoders["Payment_of_Min_Amount"].classes_)
payment_behaviour = st.selectbox("Payment Behaviour", label_encoders["Payment_Behaviour"].classes_)
credit_mix = st.selectbox("Credit Mix", label_encoders["Credit_Mix"].classes_)

if st.button("Predict Credit Score"):
    try:
        # Encode categorical features
        occ = label_encoders["Occupation"].transform([occupation])[0]
        loan = label_encoders["Type_of_Loan"].transform([type_of_loan])[0]
        pay_min = label_encoders["Payment_of_Min_Amount"].transform([payment_of_min_amount])[0]
        pay_behave = label_encoders["Payment_Behaviour"].transform([payment_behaviour])[0]
        mix = label_encoders["Credit_Mix"].transform([credit_mix])[0]

        # Construct feature array
        features = np.array([[month, age, annual_income, monthly_inhand_salary, num_bank_accounts,
                              num_credit_card, interest_rate, num_of_loan, delay_from_due_date,
                              num_of_delayed_payment, changed_credit_limit, num_credit_inquiries,
                              outstanding_debt, credit_utilization_ratio, credit_history_age,
                              total_emi_per_month, amount_invested_monthly, monthly_balance,
                              occ, loan, pay_min, pay_behave, mix]])

        # Scale input
        features_scaled = scaler.transform(features)

        # Predict
        prediction = model.predict(features_scaled)
        class_index = np.argmax(prediction[0])
        class_label = target_encoder.inverse_transform([class_index])[0]

        st.success(f"📊 Predicted Credit Score: **{class_label}**")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
