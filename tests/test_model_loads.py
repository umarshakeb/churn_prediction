import joblib
import pandas as pd

def test_save_model_load_and_predicts():
    model = joblib.load("models/best_churn_model.joblib")
    sample = pd.read_csv("data/churn_cleaned.csv", nrows=5)
    X = sample.drop(columns=["CustomerID", "Churn"])

    assert len(model.predict(X)) == 5
    probs = model.predict_proba(X)[:, 1]
    assert ((probs >= 0) & (probs <= 1)).all()