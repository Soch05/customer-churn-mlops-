"""Optimisation du Random Forest avec Optuna.

Usage (depuis la racine du projet) :
    python src/optuna_rf.py              # étude Optuna (30 trials)
"""
import argparse
from pathlib import Path

import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data import RANDOM_STATE, load_and_split  # preprocessing commun du binôme

STUDY_NAME = "study_RandomForest"
N_TRIALS = 30
# L'étude Optuna est stockée dans un fichier SQLite : on pourra relire
# les meilleurs hyperparamètres plus tard sans relancer l'optimisation.
OPTUNA_STORAGE = f"sqlite:///{Path(__file__).resolve().parent.parent / 'optuna_rf.db'}"


def compute_metrics(y_true, y_pred, y_proba):
    """Les 5 métriques demandées par l'énoncé."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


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


def make_objective(X_train, y_train, X_val, y_val):
    """Fabrique la fonction objective : les données sont chargées une seule fois."""

    def objective(trial):
        params = suggest_params(trial)  # a. hyperparamètres proposés par Optuna
        model = RandomForestClassifier(  # b. construction du modèle
            **params, random_state=RANDOM_STATE, n_jobs=-1
        )
        model.fit(X_train, y_train)  # c. entraînement sur le train

        y_pred = model.predict(X_val)  # d. prédictions sur la validation
        y_proba = model.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_pred, y_proba)  # e. métriques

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
    study.optimize(make_objective(X_train, y_train, X_val, y_val), n_trials=n_trials)

    print(f"Meilleur trial : #{study.best_trial.number}  F1 val = {study.best_value:.4f}")
    print("Meilleurs hyperparamètres :", study.best_params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    run_study(args.n_trials)