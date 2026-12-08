

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
 
from data import RANDOM_STATE, load_and_split  # preprocessing commun du binôme
 
 
def compute_metrics(y_true, y_pred, y_proba):
    """Les 5 métriques demandées par l'énoncé."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }
 
 
def run_baseline():
    X_train, X_val, _, y_train, y_val, _ = load_and_split()  # le test n'est pas touché
 
    model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
 
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    metrics = compute_metrics(y_val, y_pred, y_proba)
 
    print("Random Forest par défaut, métriques sur la validation :")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")
 
 
if __name__ == "__main__":
    run_baseline()
 