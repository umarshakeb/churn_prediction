import sys
import mlflow
import joblib
import pandas as pd
import mlflow.sklearn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from churn.features import add_engineered_features

# Loading DVC tracked cleaned chrun dataset
df = pd.read_csv("data/churn_cleaned.csv")
X = df.drop(columns=["CustomerID", "Churn"])
y = df["Churn"]

# Stratify split to ensure that the train and test sets have the same proportion of churned customers as the original dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
feature_engineer = FunctionTransformer(add_engineered_features)

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
num_cols = num_cols + ['spend_per_tenure', 'support_calls_per_tenure', 'spend_per_usage', 'friction_score', 'is_monthly_contract', 'high_support_calls']
str_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers = [
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), str_cols),
    ]
)

mlflow.set_experiment("churn")

models_dir = Path("models")
reports_dir = Path("reports")
models_dir.mkdir(parents=True, exist_ok=True)
reports_dir.mkdir(parents=True, exist_ok=True)

candidates = [
    (
        "logreg-fe",
        LogisticRegression(max_iter=1000, alpha=1.0),
        {"model": "logreg", "features":"engineered", "alpha":1.0},
    ),
    (
        "forest-fe",
        RandomForestClassifier(n_estimators=150, max_depth=10, n_jobs=-1, random_state=42),
        {"model": "random_forest", "features": "engineered", "n_estimators": 150, "max_depth": 10},
    ),
    (
        "hist-gb-fe",
        HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.1, random_state=42),
        {"model": "hist_gradient_boosting", "features": "engineered", "max_iter": 200, "max_depth": 8},
    ),
]

best_f1 = -1
best_model = ""
best_pipeline = None

for run_name, estimator, params in candidates:
    clf = Pipeline(
        steps=[
            ("fe", feature_engineer),
            ("prep", preprocessor),
            ("model", estimator),
        ]
    )

    with mlflow.start_run(run_name = run_name):
        mlflow.log_params(params)
        clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probs),            
        }
        mlflow.log_metrics(metrics)

        # Log feature importances for tree-based models
        if hasattr(estimator, "feature_importances_"):
            feature_names = clf.named_steps["prep"].get_feature_names_out()
            importances = pd.Series(estimator.feature_importances_, index=feature_names).sort_values()
            
            fig, ax = plt.subplots(figsize=(10, 7))
            importances.plot(kind="barh", ax=ax, color="#2980b9")
            ax.set_title("Feature Importances (Engineered + Raw)")
            plt.tight_layout()
            fi_path = reports_dir / f"{run_name}_feature_importance.png"
            plt.savefig(fi_path, dpi=200)
            plt.close()

        # Log full sklearn pipeline as an MLflow model
        mlflow.sklearn.log_model(clf, name="model", skops_trusted_types=["sklearn.tree._tree.Tree","churn.features.add_engineered_features", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])

        print(
            f"{run_name:12s} | F1: {metrics['f1']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f} | Acc: {metrics['accuracy']:.4f}"
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model = run_name
            best_pipeline = clf
     
best_model_path  = models_dir/"best_churn_model.joblib"
joblib.dump(best_pipeline, best_model_path)
print(f"\nSaved best model ({best_model}, F1={best_f1:.4f}) to {best_model_path}")