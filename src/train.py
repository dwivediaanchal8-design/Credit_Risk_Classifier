import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def train_models():
  print('Loading cleaned data...')
  df = pd.read_csv('data/cleaned_data.csv')

  X = df.drop('loan_status', axis=1)
  y = df['loan_status']

  print('Splitting data into train and test sets...')
  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  print('\nTraining Decision Tree Model...')
  dt_model = DecisionTreeClassifier(random_state=42)
  dt_model.fit(X_train, y_train)

  dt_pred = dt_model.predict(X_test)
  dt_acc = accuracy_score(y_test, dt_pred)
  print(f'Decision Tree Accuracy: {dt_acc * 100:.2f}%')

  print('\nTraining Random Forest Model...')
  rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
  rf_model.fit(X_train, y_train)

  rf_pred = rf_model.predict(X_test)
  rf_acc = accuracy_score(y_test, rf_pred)
  print(f'Random Forest Accuracy: {rf_acc * 100:.2f}%')

  print('\nRandom Forest Classification Report:')
  print(classification_report(y_test, rf_pred))

  # Yeh line automatically check karegi aur models folder bana degi agar nahi hua toh
  os.makedirs('models', exist_ok=True)

  print('\nSaving the best model to models/best_model.pkl...')
  joblib.dump(rf_model, 'models/best_model.pkl')
  print('Model training and saving completed successfully!')


if __name__ == '__main__':
  train_models()