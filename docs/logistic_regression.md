\# Logistic Regression : Optuna et MLflow



Optimisation des hyperparamètres d'une Logistic Regression pour prédire le

désabonnement client (dataset Telco Customer Churn, cible `Churn`).



\## Reproduire l'expérience



1\. Cloner le dépôt et créer l'environnement :

&#x20;  ```

&#x20;  git clone https://github.com/Soch05/customer-churn-mlops-.git

&#x20;  cd customer-churn-mlops-

&#x20;  conda create -n mlflow-env python=3.12

&#x20;  conda activate mlflow-env

&#x20;  pip install -r requirements.txt

&#x20;  ```

2\. Télécharger le dataset Kaggle « Telco Customer Churn » et placer le fichier

&#x20;  `WA\_Fn-UseC\_-Telco-Customer-Churn.csv` dans le dossier `data/` (ignoré par Git).

3\. Lancer le serveur MLflow dans une première fenêtre, depuis la racine du dépôt :

&#x20;  ```

&#x20;  mlflow ui

&#x20;  ```

&#x20;  L'interface est disponible sur http://127.0.0.1:5000 (adresse utilisée par

&#x20;  `mlflow.set\_tracking\_uri` dans le script).

4\. Dans une seconde fenêtre, lancer l'optimisation :

&#x20;  ```

&#x20;  python src/optuna\_lr.py

&#x20;  ```



\## Ce que fait le script



\- Prétraitement commun (`src/data.py`) : variables catégorielles encodées,

&#x20; variables numériques normalisées, découpage stratifié 60 % Train, 20 %

&#x20; Validation, 20 % Test avec `random\_state=42`.

\- Étude Optuna `study\_LogisticRegression` : 30 trials, F1-score à maximiser.

&#x20; Hyperparamètres : `C` (0,001 à 100, échelle log), `solver` (liblinear, lbfgs),

&#x20; `penalty` = l2, `class\_weight` (None, balanced), `max\_iter` = 1000.

\- MLflow : un run parent par étude, un run enfant par trial, avec paramètres,

&#x20; métriques (accuracy, precision, recall, F1, ROC-AUC), modèle, courbe ROC et

&#x20; matrice de confusion en artefacts.

\- Évaluation finale : réentraînement du meilleur modèle sur Train + Validation,

&#x20; évaluation sur Test, puis enregistrement dans le MLflow Model Registry sous le

&#x20; nom `churn\_logistic\_regression`.

## Résultats

### Meilleur trial (étude `study_LogisticRegression`, 30 trials)

| Hyperparamètre | Valeur |
|---|---|
| `C` | 0,0175 |
| `solver` | lbfgs |
| `class_weight` | balanced |
| `penalty` | l2 |
| `max_iter` | 1000 |

F1-score sur Validation : **0,6314**.

### Modèle final (réentraîné sur Train + Validation, évalué sur Test)

| Métrique | Valeur |
|---|---|
| Accuracy | 0,7445 |
| Precision | 0,5122 |
| Recall | 0,7861 |
| F1-score | 0,6203 |
| ROC-AUC | 0,8390 |

Le modèle est enregistré dans le MLflow Model Registry sous le nom
`churn_logistic_regression` (version 1).

### Justification du choix

- **`class_weight=balanced`** : environ un client sur quatre part. Sans
  pondération, le modèle favorise la classe majoritaire. Avec elle, il détecte
  mieux les clients qui risquent de partir, ce qui est l'objectif métier.
- **`C` faible (0,0175)** : régularisation forte, qui limite le surapprentissage.
  Le F1 sur Test (0,620) est proche du F1 sur Validation (0,631), signe que le
  modèle généralise bien.
- **Le F1 est la bonne métrique ici** : l'accuracy (0,745) est proche de celle d'un
  modèle qui prédirait « le client reste » pour tout le monde, car les classes
  sont déséquilibrées. Le recall (0,786) et le ROC-AUC (0,839) montrent que le
  modèle repère bien les clients qui partent.
- **Limite** : la precision est de 0,512. Environ la moitié des clients signalés
  comme à risque ne partiraient pas. Ce compromis est acceptable si le coût d'une
  action de fidélisation est faible par rapport à celui d'un client perdu.

La comparaison avec le Random Forest de l'autre membre du binôme est présentée
dans le rapport de synthèse.

