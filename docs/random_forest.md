# Random Forest : optimisation avec Optuna et suivi MLflow

**Étudiant A** — branche `Paul_feat/optuna-random-forest` — script `src/optuna_rf.py`

## 1. Objectif

Optimiser un `RandomForestClassifier` pour prédire le churn (dataset Telco Customer Churn), en maximisant le **F1-score sur l'ensemble de validation**. Chaque essai est suivi dans MLflow pour être comparé à la régression logistique de l'étudiant B.

## 2. Données et prétraitement

Le script réutilise le module commun `src/data.py`, sans modification, pour garantir le même découpage et les mêmes règles que l'étudiant B :

- suppression de `customerID` ; `TotalCharges` converti en numérique, les 11 valeurs vides (clients avec `tenure = 0`) remplacées par 0 ;
- cible `Churn` encodée en 0/1 ; variables catégorielles en one-hot (`drop_first=True`) ;
- split **stratifié 60 / 20 / 20** (train 4 225, validation 1 409, test 1 409), `random_state = 42` ;
- standardisation de `tenure`, `MonthlyCharges` et `TotalCharges`, avec un scaler ajusté sur le train uniquement.

La standardisation n'a pas d'effet sur un Random Forest (les arbres sont invariants aux transformations monotones). Elle est conservée pour respecter le prétraitement commun.

Le jeu de test n'est utilisé qu'à l'étape finale.

## 3. Reproduire les résultats

```bash
# Terminal 1, depuis la racine du projet
mlflow ui                              # http://127.0.0.1:5000

# Terminal 2, depuis la racine du projet
python src/optuna_rf.py                # étude Optuna, 30 trials
python src/optuna_rf.py --final        # étape finale (si le RF est retenu)
optuna-dashboard sqlite:///optuna_rf.db   # optionnel : http://127.0.0.1:8080
```

Le CSV doit se trouver dans `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. L'étude Optuna est stockée dans `optuna_rf.db` (ignoré par Git) ; supprimer ce fichier pour relancer une étude de zéro.

## 4. Espace de recherche

| Hyperparamètre | Intervalle |
|---|---|
| `n_estimators` | 50 à 300 |
| `max_depth` | 3 à 20 |
| `min_samples_split` | 2 à 20 |
| `min_samples_leaf` | 1 à 10 |
| `max_features` | `sqrt`, `log2` |
| `class_weight` | `None`, `balanced` |

Configuration de l'étude : `direction="maximize"`, 30 trials, sampler **TPE** avec `seed=42` (10 premiers trials aléatoires, puis recherche guidée par les trials précédents).

## 5. Organisation dans MLflow

Expérience `Telco_Customer_Churn_Optuna` :

```
study_RandomForest            parent run : meilleurs paramètres, best_val_f1
├── trial_0 … trial_29        child runs (nested=True)
│     ├── paramètres          log_params
│     ├── 5 métriques         accuracy, precision, recall, f1, roc_auc (validation)
│     ├── model/              modèle sklearn (log_model)
│     └── plots/              confusion_matrix.png, roc_curve.png (log_artifact)
final_RandomForest            étape finale : métriques test_*, modèle, figures
```

Modèle enregistré dans le Registry sous le nom `telco-churn-random-forest`.

## 6. Résultats

### Baseline (Random Forest par défaut, validation)

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.786 | 0.631 | 0.463 | 0.534 | 0.815 |

### Meilleur trial (#21, validation)

**F1 = 0.630**

| Hyperparamètre | Valeur |
|---|---|
| `n_estimators` | 65 |
| `max_depth` | 10 |
| `min_samples_split` | 11 |
| `min_samples_leaf` | 3 |
| `max_features` | `sqrt` |
| `class_weight` | `balanced` |

## 7. Analyse

**Le gain vient de la pondération des classes.** Le F1 passe de 0.534 à 0.630 (+0.096). La baseline a une bonne capacité de classement (ROC-AUC 0.815) mais, avec le seuil par défaut de 0.5, elle ne détecte que 46 % des clients qui résilient. Avec `class_weight="balanced"`, les erreurs sur la classe minoritaire (~26.5 % de churn) pèsent plus lourd : le recall augmente fortement, au prix d'une précision plus faible, et le F1 progresse.

**L'optimisation plafonne vite.** Le trial 0 atteint déjà 0.6235. Les 29 trials suivants n'apportent que +0.0065, alors que l'incertitude statistique sur un F1 calculé sur 1 409 clients est de l'ordre de ±0.02. Une fois `class_weight="balanced"` choisi, les autres hyperparamètres ont un effet faible et les meilleurs trials sont statistiquement indiscernables.

**Le modèle retenu est régularisé.** Profondeur 10, au moins 3 exemples par feuille et 65 arbres seulement : un modèle léger, peu exposé au sur-apprentissage, pour une performance équivalente aux configurations plus lourdes.

## 8. Limites et perspectives

- **Biais de sélection.** Le meilleur F1 de validation est optimiste : il est le maximum de 30 scores bruités. Seule l'évaluation finale sur le test, faite une seule fois, donne une estimation non biaisée.
- **Une seule validation fixe.** Une validation croisée stratifiée rendrait la comparaison entre trials plus robuste, au prix d'un temps de calcul multiplié par le nombre de folds.
- **Seuil de décision.** Pour maximiser le F1, ajuster le seuil de classification sur la validation (courbe precision-recall) apporterait probablement plus que l'optimisation des hyperparamètres.
- **Prétraitement hors pipeline.** Le scaler n'est pas sauvegardé avec le modèle : le modèle enregistré attend des données déjà prétraitées par `load_and_split()`. Un `sklearn.Pipeline` regroupant prétraitement et modèle rendrait le modèle du Registry utilisable directement sur des données brutes.

## 9. Évaluation finale

À compléter après la comparaison avec la régression logistique (§5 de l'énoncé). Si le Random Forest est retenu : `python src/optuna_rf.py --final`, puis reporter ici les métriques `test_*` du run `final_RandomForest` et la version du modèle dans le Registry.