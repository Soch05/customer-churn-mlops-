"""Optimisation d'une Logistic Regression avec Optuna, suivie avec MLflow."""
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data import load_and_split

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "Telco_Customer_Churn_Optuna"
N_TRIALS = 30
REGISTERED_NAME = "churn_logistic_regression"

X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()


def compute_metrics(model, X, y):
    """Calcule les 5 métriques demandées."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def log_plots(model, X, y):
    """Enregistre la courbe ROC et la matrice de confusion comme artefacts."""
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax = plt.subplots()
        RocCurveDisplay.from_estimator(model, X, y, ax=ax)
        path = Path(tmp) / "roc_curve.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(str(path))

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_estimator(model, X, y, ax=ax)
        path = Path(tmp) / "confusion_matrix.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        mlflow.log_artifact(str(path))


def objective(trial):
    # a. hyperparamètres proposés par Optuna
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }
    # un child run MLflow par trial
    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        # b, c. construire et entraîner sur Train
        model = LogisticRegression(**params, random_state=42)
        model.fit(X_train, y_train)
        # d, e. prédire et évaluer sur Validation
        metrics = compute_metrics(model, X_val, y_val)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        log_plots(model, X_val, y_val)
    return metrics["f1"]


def train_final(best_params):
    """Réentraîne sur Train+Validation, évalue sur Test, enregistre dans le Registry."""
    params = {**best_params, "penalty": "l2", "max_iter": 1000}
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    with mlflow.start_run(run_name="final_LogisticRegression"):
        model = LogisticRegression(**params, random_state=42)
        model.fit(X_full, y_full)
        metrics = compute_metrics(model, X_test, y_test)
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        info = mlflow.sklearn.log_model(model, name="model")
        log_plots(model, X_test, y_test)
    mlflow.register_model(model_uri=info.model_uri, name=REGISTERED_NAME)
    print("Métriques sur Test :", {k: round(v, 4) for k, v in metrics.items()})


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    # un parent run par optimisation
    with mlflow.start_run(run_name="study_LogisticRegression"):
        study = optuna.create_study(
            direction="maximize",
            study_name="study_LogisticRegression",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=N_TRIALS)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1_val", study.best_value)

    print("Meilleur F1 (validation) :", round(study.best_value, 4))
    print("Meilleurs hyperparamètres :", study.best_params)
    train_final(study.best_params)


if __name__ == "__main__":
    main()