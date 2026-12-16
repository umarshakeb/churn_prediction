from pathlib import Path
import pandas as pd

input_path = Path("data/churn.csv")
output_path = Path("data/churn_cleaned.csv")

df = pd.read_csv(input_path)
null_rows = df[df.isnull().any(axis=1)]
print(f"Number of rows with null values: {len(null_rows)}")

df_clean = df.dropna(subset=["CustomerID", "Churn"]).copy()

assert df_clean.isnull().sum().sum() == 0, "There are still null values in the cleaned DataFrame."

df_clean.to_csv(output_path, index=False)
print(f"Saved {len(df_clean)} clean rows to {output_path}")