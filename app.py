import joblib
import numpy as np
import pandas as pd
import streamlit as st

@st.cache_resource
def load_model():
  return joblib.load('models/best_model.pkl')

model = load_model()

st.set_page_config(
    page_title='Credit Risk Classifier', page_icon='💳', layout='centered'
)

st.title('💳 Credit Risk Classifier App')
st.write(
    'Yeh app machine learning (Random Forest) ka use karke yeh batati hai ki'
    ' customer ko loan dena safe hai ya nahi.'
)

st.markdown('---')

st.subheader('📝 Enter Customer Details:')

person_age = st.number_input('Age (Umr)', min_value=18, max_value=100, value=25)
person_income = st.number_input(
    'Annual Income (Saalana Aamdani)', min_value=1000, value=50000
)
person_home_ownership = st.selectbox(
    'Home Ownership (Ghar apna hai ya rent par)', ['RENT', 'OWN', 'MORTGAGE', 'OTHER']
)
person_emp_length = st.number_input(
    'Employment Length in Years (Job ka anubhav)',
    min_value=0.0,
    max_value=50.0,
    value=3.0,
)
loan_intent = st.selectbox(
    'Loan Intent (Loan kis liye chahiye)',
    ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'],
)
loan_grade = st.selectbox(
    'Loan Grade (A, B, C, D, E, F, G)', ['A', 'B', 'C', 'D', 'E', 'F', 'G']
)
loan_amnt = st.number_input('Loan Amount (Kitna loan chahiye)', min_value=500, value=10000)
loan_int_rate = st.number_input('Loan Interest Rate (%)', min_value=1.0, max_value=30.0, value=11.5)
loan_percent_income = st.slider(
    'Loan Percent Income (Aamdani ka kitna hissa loan hai)', 0.0, 1.0, 0.15
)
cb_person_default_on_file = st.selectbox(
    'Historical Default (Kya pehle kabhi default kiya hai?)', ['N', 'Y']
)
cb_preson_cred_hist_length = st.number_input(
    'Credit History Length (Saloon mein)', min_value=1, max_value=30, value=3
)

if st.button('Check Credit Risk 🚀'):
  home_dict = {'RENT': 0, 'OWN': 1, 'MORTGAGE': 2, 'OTHER': 3}
  intent_dict = {
      'EDUCATION': 0,
      'MEDICAL': 1,
      'VENTURE': 2,
      'PERSONAL': 3,
      'HOMEIMPROVEMENT': 4,
      'DEBTCONSOLIDATION': 5,
  }
  grade_dict = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6}
  default_dict = {'N': 0, 'Y': 1}

  input_data = [[
      person_age,
      person_income,
      home_dict.get(person_home_ownership, 0),
      person_emp_length,
      intent_dict.get(loan_intent, 0),
      grade_dict.get(loan_grade, 0),
      loan_amnt,
      loan_int_rate,
      loan_percent_income,
      default_dict.get(cb_person_default_on_file, 0),
      cb_preson_cred_hist_length,
  ]]

  prediction = model.predict(input_data)
  probability = model.predict_proba(input_data)

  st.markdown('---')
  st.subheader('📊 Result:')

  if prediction[0] == 0:
    st.success(
        f'✅ **Status: Loan Approved (Safe Customer)** \nConfidence: '
        f'{probability[0][0]*100:.2f}%'
    )
  else:
    st.error(
        f'❌ **Status: Loan Rejected (High Risk / Default)** \nConfidence:'
        f' {probability[0][1]*100:.2f}%'
    )