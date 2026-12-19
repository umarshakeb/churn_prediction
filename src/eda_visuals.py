from pathlib import Path
import mlflow
import pandas as pd

out_dir = Path("reports")
out_dir.mkdir(parents=True, exist_ok=True)
report_path = out_dir / "eda_summary.md"
mlflow.set_experiment("churn")

df = pd.read_csv("data/churn_cleaned.csv")

num_cols = [col for col in df.columns if df[col].dtype in  ['int64', 'float64'] and col != 'CustomerID' and col != 'Churn']
str_cols = [col for col in df.columns if df[col].dtype in ['object', 'str']]

lines = [
    "# Exploratory Data Analysis (EDA) Summary\n",
    f"- **Total Rows:** {df.shape[0]:,}",
    f"- **Total Columns:** {df.shape[1]}\n",
    "## 1. Target Balance (`Churn`)",
    pd.DataFrame({
        "Count": df["Churn"].value_counts(),
        "Percentage (%)": (df["Churn"].value_counts(normalize=True) * 100).round(2)
    }).to_markdown(),
    "\n## 2. Feature Means: Retained (0) vs. Churned (1)",
    df.groupby("Churn")[num_cols].mean().T.round(2).to_markdown(),
    "\n## 3. Linear Correlation with Churn",
    df[num_cols + ["Churn"]].corr()["Churn"].sort_values(ascending=False).round(3).to_frame("Correlation").to_markdown(),
    "\n## 4. Churn Rate by Category"
]

for col in str_cols:
    cat_summary = df.groupby(col)["Churn"].agg(
        Count="count",
        Churn_Pct=lambda s: round(s.mean() * 100, 2)
    )
    lines.append(f"\n### {col}")
    lines.append(cat_summary.to_markdown())

report_text = "\n".join(lines)
report_path.write_text(report_text, encoding="utf-8")
print(f"Saved EDA report to {report_path}")
with mlflow.start_run(run_name="eda-analysis"):
    mlflow.log_artifact(str(report_path), artifact_path="eda_report")
print(f"EDA report logged to MLflow under experiment 'churn'.")