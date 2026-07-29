# 💳 Credit Risk Classifier

A machine learning project built using Python, Scikit-Learn, and Streamlit to predict whether a loan applicant is likely to repay their loan or default. This project compares **Decision Tree** and **Random Forest** algorithms and deploys an interactive web app for real-time predictions.

---

## 🚀 Project Overview

Financial institutions and banks evaluate multiple factors (such as age, income, employment length, loan amount, and credit history) before approving loans. This project automates that risk assessment process using supervised machine learning models. 

---

## 🛠️ Technologies & Libraries Used

* **Python:** Core programming language.
* **Pandas & NumPy:** Data manipulation, cleaning, and preprocessing.
* **Scikit-Learn:** Machine learning algorithms (Decision Tree, Random Forest) and model evaluation metrics.
* **Matplotlib & Seaborn:** Data visualization and exploratory data analysis.
* **Joblib:** Model serialization (saving and loading trained models).
* **Streamlit:** Interactive web application framework for deployment.

---

## 📂 Project Folder Structure

```text
Credit_Risk_Classifier/
│
├── data/
│   ├── credit_risk_dataset.csv  # Raw dataset
│   └── cleaned_data.csv         # Cleaned dataset after preprocessing
│
├── notebooks/
│   └── exploratory.ipynb        # Jupyter notebook for analysis
│
├── src/
│   ├── data_preprocessing.py    # Data cleaning and encoding script
│   ├── train.py                 # Model training and evaluation script
│   └── predict.py               # Sample prediction test script
│
├── models/
│   └── best_model.pkl           # Saved trained Random Forest model
│
├── app.py                       # Streamlit web application
├── requirements.txt             # Required Python libraries
└── README.md                    # Project documentation