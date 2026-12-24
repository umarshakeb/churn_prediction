import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = joblib.load("models/best_churn_model.joblib")
df = pd.read_csv("data/churn_test_cleaned.csv")
X = df.drop(columns=["CustomerID", "Churn"])
y = df["Churn"]

preds = model.predict(X)
probs = model.predict_proba(X)[:, 1]

print(f"Rows: {len(df)}  Churn rate: {y.mean():.3f}")
print(f"Accuracy: {accuracy_score(y, preds):.4f}")
print(f"F1:       {f1_score(y, preds):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y, probs):.4f}")

print("\nChurn rate by Contract Length (testing file):")
print(df.groupby("Contract Length")["Churn"].mean().round(3))