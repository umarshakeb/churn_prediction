import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

df = pd.read_csv(r"./data/churn_cleaned.csv")
num_cols = [col for col in df.columns if df[col].dtype in  ['int64', 'float64'] and col != 'CustomerID' and col != 'Churn']
str_cols = [col for col in df.columns if df[col].dtype in ['object', 'str']]


print("\n------ Shape & Exact Column Names -------")
print(f"Shape of dataset: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print(f"Column names: {list(df.columns)}")

print("\n------ Data Types & Missing Values -------")
print(f"Data types : \n{df.dtypes}")
print(f"Missing values: \n{df.isnull().sum()}")
print(f"Description of dataset: \n{df.describe()}")

print("\n------ Target Column Balance -------")
summary_target = pd.DataFrame(
    {
        "Count": df['Churn'].value_counts(),
        "Percentage": (df['Churn'].value_counts(normalize =True)*100).round(2)
    }
)
print(f"Target column balance: \n {summary_target}")

print("\n------ Ordering and ID leakage check -------")
print(f"CustomerID correlation with churn: {round(df['CustomerID'].corr(df['Churn']), 4)}")
print(f"First 10 rows Churn values: \n{df['Churn'].head(10)}")
print(f"Last 10 rows Churn values: \n{df['Churn'].tail(10)}")

print("\n------ Feature Means with Churn vs Non Churn (numerical)-------")
print(f"Numerical columns: {num_cols}")
print(f"String columns: {str_cols}")
print(f"Feature means with Churn: {df.groupby('Churn')[num_cols].mean().T.round(2)}\n")

print("\n ----- Correlation with Churn -------")
print(f"{df[num_cols + ['Churn']].corr()['Churn'].sort_values(ascending=False).round(3)}\n")


print("\n ----- Correlation with categorical variables -------")
for col in str_cols:
    cat_summary = df.groupby(col)['Churn'].agg(Count = 'count', Churn_pct = lambda x: round(x.mean(),2))
    print(f"---{col}---")
    print(cat_summary,"\n")