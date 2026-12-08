"""Optimisation du Random Forest avec Optuna, suivi avec MLflow.

Usage (depuis la racine du projet, avec `mlflow ui` lancé dans un autre terminal) :
    python src/optuna_rf.py              # étape 4 : étude Optuna (30 trials)
    python src/optuna_rf.py --final      # étape 6 : modèle final + MLflow Registry
"""
import argparse
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on sauvegarde les figures dans des fichiers
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data import RANDOM_STATE, load_and_split  # preprocessing commun du binôme

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
STUDY_NAME = "study_RandomForest"
N_TRIALS = 30
# L'étude Optuna est stockée dans un fichier SQLite : l'étape finale (--final)
# peut ainsi relire les meilleurs hyperparamètres sans relancer l'optimisation.
OPTUNA_STORAGE = f"sqlite:///{Path(__file__).resolve().parent.parent / 'optuna_rf.db'}"
REGISTERED_MODEL_NAME = "telco-churn-random-forest"
# Les versions récentes de MLflow sérialisent avec skops, qui refuse par défaut la
# structure interne des arbres. Le modèle vient de nous : on autorise ce type.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


# --------------------------------------------------------------------------- #
# Fonctions utilitaires
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, y_proba):
    """Les 5 métriques demandées par l'énoncé."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def log_figures(y_true, y_pred, y_proba, prefix=""):
    """Sauvegarde la matrice de confusion et la courbe ROC comme artefacts MLflow."""
    with tempfile.TemporaryDirectory() as tmp:
        cm_path = Path(tmp) / f"{prefix}confusion_matrix.png"
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, cmap="Blues")
        plt.title("Matrice de confusion")
        plt.savefig(cm_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        roc_path = Path(tmp) / f"{prefix}roc_curve.png"
        RocCurveDisplay.from_predictions(y_true, y_proba)
        plt.plot([0, 1], [0, 1], "k--", label="Aléatoire")
        plt.title("Courbe ROC")
        plt.legend()
        plt.savefig(roc_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(roc_path), artifact_path="plots")


def suggest_params(trial):
    """Espace de recherche imposé par l'énoncé (section 4.1)."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


# --------------------------------------------------------------------------- #
# Étape 4 : optimisation (1 parent run, 1 child run par trial)
# --------------------------------------------------------------------------- #
def make_objective(X_train, y_train, X_val, y_val):
    """Fabrique la fonction objective : les données sont chargées une seule fois."""

    def objective(trial):
        params = suggest_params(trial)  # a. hyperparamètres proposés par Optuna

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            model = RandomForestClassifier(  # b. construction du modèle
                **params, random_state=RANDOM_STATE, n_jobs=-1
            )
            model.fit(X_train, y_train)  # c. entraînement sur le train

            y_pred = model.predict(X_val)  # d. prédictions sur la validation
            y_proba = model.predict_proba(X_val)[:, 1]
            metrics = compute_metrics(y_val, y_pred, y_proba)  # e. métriques

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model,
                name="model",
                input_example=X_train.head(3),
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            log_figures(y_val, y_pred, y_proba)

        return metrics["f1"]  # Optuna maximise le F1 sur la validation

    return objective


def run_study(n_trials=N_TRIALS):
    X_train, X_val, _, y_train, y_val, _ = load_and_split()  # le test n'est pas touché

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),  # reproductible
        storage=OPTUNA_STORAGE,
        load_if_exists=False,  # erreur si l'étude existe déjà : supprimer optuna_rf.db pour relancer
    )

    with mlflow.start_run(run_name=STUDY_NAME):
        mlflow.set_tag("model", "RandomForest")
        study.optimize(make_objective(X_train, y_train, X_val, y_val), n_trials=n_trials)

        # Résumé de l'étude dans le parent run
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_f1", study.best_value)
        mlflow.set_tag("best_trial", study.best_trial.number)

    print(f"Meilleur trial : #{study.best_trial.number}  F1 val = {study.best_value:.4f}")
    print("Meilleurs hyperparamètres :", study.best_params)


# --------------------------------------------------------------------------- #
# Étape 6 : réentraînement sur train + val, évaluation sur test, Registry
# --------------------------------------------------------------------------- #
def run_final():
    study = optuna.load_study(study_name=STUDY_NAME, storage=OPTUNA_STORAGE)
    best_params = study.best_params

    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])

    with mlflow.start_run(run_name="final_RandomForest"):
        mlflow.set_tag("model", "RandomForest")
        mlflow.set_tag("stage", "final_test_evaluation")

        model = RandomForestClassifier(**best_params, random_state=RANDOM_STATE, n_jobs=-1)
        model.fit(X_full, y_full)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_proba)

        mlflow.log_params(best_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_full.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        log_figures(y_test, y_pred, y_proba, prefix="test_")

    mlflow.register_model(model_uri=model_info.model_uri, name=REGISTERED_MODEL_NAME)

    print("Métriques sur le test :")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="étape 6 : modèle final + Registry")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    if args.final:
        run_final()
    else:
        run_study(args.n_trials)
