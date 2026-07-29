import joblib
import pandas as pd


def predict_credit_risk():
  print("Loading the trained model...")
  model = joblib.load("models/best_model.pkl")

  print("\nChecking credit risk for a new customer...")

  sample_data = [[
      25,  # person_age
      60000,  # person_income
      2,  # person_home_ownership
      3.0,  # person_emp_length
      1,  # loan_intent
      0,  # loan_grade
      10000,  # loan_amnt
      11.5,  # loan_int_rate
      0.15,  # loan_percent_income
      0,  # cb_person_default_on_file
      3,  # cb_preson_cred_hist_length
  ]]

  prediction = model.predict(sample_data)
  probability = model.predict_proba(sample_data)

  print("\n--- Prediction Result ---")
  if prediction[0] == 0:
    print("Status: Loan Approved (Non-Default / Safe Customer)")
    print(
        f"Confidence Score: {probability[0][0] * 100:.2f}% (Safe hone ka"
        " chance)"
    )
  else:
    print("Status: Loan Rejected (High Risk / Default Customer)")
    print(
        f"Confidence Score: {probability[0][1] * 100:.2f}% (Default hone ka"
        " risk)"
    )


if __name__ == "__main__":
  predict_credit_risk()