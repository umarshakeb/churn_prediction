import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/churn_cleaned.csv")
X = df.drop(columns=["CustomerID", "Churn"])
y = df["Churn"]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
str_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

print(num_cols)
print(str_cols)

print(f"{'feature':20s} single-feature ROC-AUC")
for col in num_cols:
    auc = roc_auc_score(y, df[col])
    print(f"{col:20s} {max(auc, 1-auc):.4f}")

for col in str_cols:
    print(f" Churn rate by column {col}:")
    print(df.groupby(col)['Churn'].mean().round(3))