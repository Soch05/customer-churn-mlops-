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

