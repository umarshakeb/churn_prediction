from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

df = pd.read_csv(r"./data/churn_cleaned.csv")
print(df.shape)
print(df.info())
cols_to_drop = [col for col in df.columns if df[col].dtype in ["object", "Object", "str"]]
print(cols_to_drop)
df = df.drop(cols_to_drop, axis=1)
print(df.shape)
X,y = df.drop(["CustomerID", "Churn"], axis=1), df["Churn"]

def test_repro(split_seed, model_seed):
    X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=split_seed)
    model = RandomForestClassifier(n_estimators=30, max_depth=4, random_state=model_seed)
    model.fit(X_train, y_train)
    return round(accuracy_score(y_test, model.predict(X_test)), 3)

print("No Seed:", [test_repro(None, None) for _ in range(3)])
print("Seed:", [test_repro(42, 42) for _ in range(3)])
