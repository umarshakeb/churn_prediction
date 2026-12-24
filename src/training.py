import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.features import add_engineered_features

BASE_NUM = ["Age", "Tenure", "Usage Frequency", "Support Calls",
            "Payment Delay", "Total Spend", "Last Interaction"]
RATIOS = ["spend_per_tenure", "support_calls_per_tenure", "spend_per_usage", "friction_score"]
RULE_FLAGS = ["is_monthly_contract", "high_support_calls"]  # encode rules that didn't transfer
CAT_COLS = ["Gender", "Subscription Type", "Contract Length"]
FEATURE_SETS = {"all": BASE_NUM + RATIOS + RULE_FLAGS, "no_rules": BASE_NUM + RATIOS}

def load_data(path):
    '''Load data from csv file'''
    df = pd.read_csv(path)
    return df.drop(columns=["CustomerID", "Churn"]), df["Churn"].astype(int)

def build_estimator(cfg,seed):
    kind = cfg["model"]
    kwargs = {k:v for k,v in cfg.items() if k!="model"}
    if kind == "logreg":
        return LogisticRegression(max_iter=1000, **kwargs)
    if kind == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=seed, **kwargs)
    if kind == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, **kwargs)
    raise ValueError(f"Unknown model type: {kind}")

def build_pipeline(estimator, num_cols):
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([
        ("fe", FunctionTransformer(add_engineered_features)),
        ("prep", prep),
        ("model", estimator),
    ])

def pick_threshold(y, probs):
    """Threshold that maximises balanced accuracy (avoids 'predict churn for everyone')."""
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
    scores = [balanced_accuracy_score(y, (probs >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])

def score(y, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds)),
        "f1": float(f1_score(y, preds)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "predicted_churn_rate": float(preds.mean()),
    }

def main():
    params = yaml.safe_load(Path('params.yaml').read_text())
    seed = params['seed']
    cv_folds = params['cv_fold']

    X_train, y_train = load_data(params['data']['train'])
    X_ext, y_ext = load_data(params['data']['external'])
    X_val, X_hold, y_val, y_hold = train_test_split(X_ext, y_ext,test_size=params['split']['holdout_fraction'], random_state=seed, stratify=y_ext,)
    print(f"train={len(X_train)}  val={len(X_val)}  holdout={len(X_hold)}\n")

    models_dir = Path("models")
    reports_dir = Path("reports/figures")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_experiment("churn")
    results = []

    with mlflow.start_run(run_name='selection'):
        mlflow.log_params({
            "seed": seed,
            "cv_folds": cv_folds,
            "holdout_fraction": params['split']['holdout_fraction'],
            "selection_metric": "val_roc_auc",
            "threshold_metric": "val_balanced_accuracy",
        })

        #--------Model selection: fit on train, check on validation-----------
        for name, cfg in params['candidates'].items():
            print(name, cfg)
            for fs in params['feature_sets']:
                run_name = f"{name}-{fs}"
                clf = build_pipeline(build_estimator(cfg, seed), FEATURE_SETS[fs])
                with mlflow.start_run(run_name=run_name, nested=True):
                    mlflow.log_params({**cfg, "feature_set":fs})
                    metrics = {}
                    if cv_folds>=2:
                        metrics['cv_train_f1'] = float(cross_val_score(clf, X_train, y_train, cv=cv_folds, scoring="f1").mean())
                    
                    clf.fit(X_train, y_train)
                    val_probs = clf.predict_proba(X_val)[:, 1]
                    threshold = pick_threshold(y_val, val_probs)
                    val = score(y_val, val_probs, threshold)
                    metrics.update({f"val_{k}": v for k,v in val.items()})
                    metrics['threshold'] = threshold
                    mlflow.log_metrics(metrics)
                print(
                    f"{run_name:22s} | cv_f1 {metrics.get('cv_train_f1', float('nan')):.4f} | "
                    f"val_auc {val['roc_auc']:.4f} | val_bal_acc {val['balanced_accuracy']:.4f} | "
                    f"thr {threshold:.2f}"
                )
                print(val)
                results.append({"name": run_name, "pipeline": clf,
                                "threshold": threshold, "val": val})
        best = max(results, key= lambda r: r['val']['roc_auc'])
        # print(best)

        # --- Final evaluation: holdout, scored once ---
        hold_probs = best['pipeline'].predict_proba(X_hold)[:, 1]
        hold = score(y_hold, hold_probs, best['threshold'])
        baseline_acc = float(max(y_hold.mean(), 1-y_hold.mean()))

        with mlflow.start_run(run_name=f"final-{best['name']}", nested=True):
            mlflow.log_params({"winner": best["name"], "threshold": best["threshold"]})
            mlflow.log_metrics({f"holdout_{k}": v for k, v in hold.items()})
            mlflow.log_metric("holdout_baseline_accuracy", baseline_acc)
            
            model_step = best["pipeline"].named_steps["model"]
            
            if hasattr(model_step, "feature_importances_"):
                names = best["pipeline"].named_steps["prep"].get_feature_names_out()
                imp = pd.Series(model_step.feature_importances_, index=names).sort_values()
                fig, ax = plt.subplots(figsize=(10, 7))
                imp.plot(kind="barh", ax=ax, color="#2980b9")
                ax.set_title(f"Feature importances ({best['name']})")
                plt.tight_layout()
                fi_path = reports_dir / f"{best['name']}_feature_importance.png"
                plt.savefig(fi_path, dpi=200)
                plt.close()
                mlflow.log_artifact(str(fi_path), artifact_path="feature_importance")

            mlflow.sklearn.log_model(best["pipeline"], name="model", code_paths=["src/churn"],skops_trusted_types=["sklearn.tree._tree.Tree","churn.features.add_engineered_features", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])

    # --- Save outputs ---
    joblib.dump(best["pipeline"], models_dir / "best_churn_model.joblib")
    (models_dir / "model_meta.json").write_text(json.dumps({
        "candidate": best["name"],
        "threshold": best["threshold"],
        "selected_by": "val_roc_auc",
    }, indent=2))
    Path("metrics.json").write_text(json.dumps({
        "winner": best["name"],
        "threshold": best["threshold"],
        "val": best["val"],
        "holdout": hold,
        "holdout_baseline_accuracy": baseline_acc,
    }, indent=2))

    print(f"\nWinner: {best['name']} (threshold {best['threshold']:.2f})")
    print(f"Holdout  | acc {hold['accuracy']:.4f} (baseline {baseline_acc:.4f}) | "
          f"bal_acc {hold['balanced_accuracy']:.4f} | f1 {hold['f1']:.4f} | "
          f"auc {hold['roc_auc']:.4f} | predicted churn rate {hold['predicted_churn_rate']:.3f}")
    
if __name__ =="__main__":
    main()