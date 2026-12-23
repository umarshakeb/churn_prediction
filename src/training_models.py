import sys
import mlflow
import joblib
import pandas as pd
import mlflow.sklearn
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

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
str_cols = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers = [
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), str_cols),
    ]
)
mlflow.set_experiment("churn")

def run(name, model, params):
    clf = Pipeline(steps = [("preprocessor", preprocessor), ("model", model)])
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        clf.fit(X_train, y_train)
        joblib.dump(clf, f"models/{name}.joblib")
        predictions = clf.predict(X_test)
        mlflow.sklearn.log_model(clf, name=name, skops_trusted_types=["sklearn.tree._tree.Tree"])
        mlflow.log_metric("accuracy", accuracy_score(y_test, predictions))
        mlflow.log_metric("f1_score", f1_score(y_test, predictions))
        print(f"Model: {name}, Accuracy: {round(accuracy_score(y_test, predictions),3)}, F1 Score: {round(f1_score(y_test, predictions),3)}")
        

run("logreg", LogisticRegression(max_iter=500), {"model":"logreg", "C":1.0})
run("rf_small", RandomForestClassifier(n_estimators=20, max_depth=3, random_state=42), {"model":"rf", "n_estimators":20, "max_depth":3})
run("rf_large", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42), {"model":"rf", "n_estimators":200, "max_depth":8})
