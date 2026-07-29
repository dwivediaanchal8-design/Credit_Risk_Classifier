import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_data(input_path, output_path):
  print('Loading raw data...')
  df = pd.read_csv(input_path)

  print('Handling missing values...')
  if 'person_emp_length' in df.columns:
    df['person_emp_length'] = df['person_emp_length'].fillna(
        df['person_emp_length'].median()
    )
  if 'loan_int_rate' in df.columns:
    df['loan_int_rate'] = df['loan_int_rate'].fillna(
        df['loan_int_rate'].median()
    )

  print('Removing duplicate rows...')
  df.drop_duplicates(inplace=True)

  print('Encoding categorical columns...')
  categorical_cols = df.select_dtypes(include=['object']).columns

  label_encoders = {}
  for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

  print(f'Saving cleaned data to {output_path}...')
  df.to_csv(output_path, index=False)
  print('Data preprocessing completed successfully!')


if __name__ == '__main__':
  input_file = 'data/credit_risk_dataset.csv'
  output_file = 'data/cleaned_data.csv'

  preprocess_data(input_file, output_file)