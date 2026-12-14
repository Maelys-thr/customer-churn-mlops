# customer-churn-mlops

Prédiction du churn client (jeu de données **Telco Customer Churn**) avec optimisation des hyperparamètres par **Optuna** et suivi des expériences avec **MLflow**, en travail collaboratif sur **GitHub**.

Projet réalisé dans le cadre du TP MLOps du cours *Gestion de projet IA* (ESME, Ingé3).

| Rôle | Étudiante | Modèle | Branche |
|---|---|---|---|
| Étudiante A | Maëlys Bouazza | Random Forest | `feat/optuna-random-forest` |
| Étudiante B | Marie-Noëlle Anton-Geoffry | Logistic Regression | `feat/optuna-logistic-regression` |

## Structure du dépôt

```
customer-churn-mlops/
├── data/                                   # CSV Kaggle (non versionné, voir « Données »)
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb  # analyse exploratoire et justification du prétraitement
├── src/
│   ├── config.py                           # paramètres communs (chemins, découpage, serveur MLflow, nb de trials)
│   ├── preprocessing.py                    # chargement, nettoyage, encodage, normalisation, découpage
│   ├── evaluate.py                         # métriques et graphiques communs (ROC, matrice de confusion)
│   ├── optimize_random_forest.py           # étudiante A: Optuna + MLflow pour le Random Forest
│   ├── optimize_logistic_regression.py     # étudiante B: Optuna + MLflow pour la Logistic Regression
│   ├── analyze_logistic_regression.py      # étudiante B: analyse de l'étude LR à partir des runs MLflow
│   └── train_final_model.py                # modèle final: réentraînement, évaluation sur le test, Model Registry
├── requirements.txt
└── README.md
```

## Installation de l'environnement

```bash
conda create -n mlflow-env python=3.12 -y
conda activate mlflow-env
pip install -r requirements.txt
```

Versions utilisées: Python 3.12, mlflow 3.18.1, optuna 5.1.0, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2.

## Données

Le CSV n'est pas versionné (bonne pratique: Git n'est pas fait pour stocker des données).

1. Télécharger le jeu de données sur Kaggle: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
2. Placer le fichier `WA_Fn-UseC_-Telco-Customer-Churn.csv` dans le dossier `data/`.

## Configuration du serveur MLflow

Depuis la **racine du dépôt**, dans un premier terminal (à laisser ouvert):

```bash
conda activate mlflow-env
mlflow ui
```

- interface: <http://127.0.0.1:5000>;
- MLflow crée à la racine `mlflow.db` (suivi des runs et Model Registry, base SQLite) et `mlartifacts/` (modèles, graphiques); ces deux éléments sont exclus de Git (`.gitignore`);
- les scripts s'y connectent avec `mlflow.set_tracking_uri("http://127.0.0.1:5000")` et enregistrent tous leurs runs dans l'expérimentation commune `Telco_Customer_Churn_Optuna`.

## Prétraitement commun (identique pour A et B)

Détails et justification dans le notebook `notebooks/01_exploratory_data_analysis.ipynb`.

- suppression de `customerID` (identifiant sans valeur prédictive);
- `TotalCharges` converti en numérique: les 11 valeurs vides correspondent aux 11 clients avec `tenure = 0`, jamais facturés, et sont remplacées par 0;
- cible encodée: `No` → 0, `Yes` → 1 (classe positive = client qui part, 26,5 % des clients);
- 16 variables catégorielles encodées en one-hot (`OneHotEncoder`, une seule colonne pour les variables binaires);
- 3 variables numériques (`tenure`, `MonthlyCharges`, `TotalCharges`) normalisées avec `StandardScaler`;
- encodage et normalisation intégrés au `Pipeline` du modèle: ajustés sur le train uniquement, donc sans fuite d'information;
- découpage stratifié **60 % train / 20 % validation / 20 % test** avec `random_state = 42`: la validation sert à l'optimisation Optuna, le test est réservé à l'évaluation finale du meilleur modèle.

## Optimisation et suivi des expériences

Chaque étudiante lance une étude Optuna de **30 trials** qui **maximise le F1-score** sur l'ensemble de validation (métrique principale, adaptée au déséquilibre des classes).

Organisation dans MLflow (runs imbriqués):
- un **parent run** par étude (`study_RandomForest`, `study_LogisticRegression`): paramètres de l'étude, meilleurs hyperparamètres, `best_f1_score`, `best_child_run_id`, graphique d'évolution du F1-score au fil des trials (`optuna/optimization_history.png`);
- un **child run** par trial (`trial_0` à `trial_29`): hyperparamètres testés, métriques de validation (`accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`), modèle (`Pipeline` prétraitement + classifieur) et artéfacts `plots/roc_curve.png` et `plots/confusion_matrix.png`.

### Étudiante A: Random Forest

Espace de recherche:

| Hyperparamètre | Valeurs |
|---|---|
| `n_estimators` | entier dans [50, 300] |
| `max_depth` | entier dans [3, 20] |
| `min_samples_split` | entier dans [2, 20] |
| `min_samples_leaf` | entier dans [1, 10] |
| `max_features` | `sqrt`, `log2` |
| `class_weight` | `None`, `balanced` |

Lancement (second terminal, serveur MLflow démarré):

```bash
conda activate mlflow-env
python src/optimize_random_forest.py
```

L'échantillonneur Optuna (`TPESampler`) et le Random Forest utilisent `random_state = 42`: l'étude est reproductible sur une même machine (voir la remarque sur la reproductibilité entre machines dans « Modèle final et Model Registry »).

> Remarque technique: MLflow 3 sauvegarde les modèles scikit-learn au format sécurisé `skops`. Le type interne des arbres (`sklearn.tree._tree.Tree`) doit donc être déclaré explicitement comme sûr (`skops_trusted_types`) lors du `log_model`.

### Étudiante B: Logistic Regression

Espace de recherche:

| Hyperparamètre | Valeurs |
|---|---|
| `C` | réel dans [0,001, 100], échelle logarithmique |
| `solver` | `liblinear`, `lbfgs` |
| `penalty` | `l2` (fixe) |
| `class_weight` | `None`, `balanced` |
| `max_iter` | 1000 (fixe) |

`C` est tiré sur une échelle logarithmique car l'intervalle couvre cinq ordres de grandeur: un tirage uniforme placerait presque tous les essais au-dessus de 1.

Lancement (second terminal, serveur MLflow démarré):

```bash
conda activate mlflow-env
python src/optimize_logistic_regression.py
```

Le `TPESampler` et la Logistic Regression utilisent `random_state = 42`: l'étude est reproductible.

Résultat de l'étude (30 trials, F1-score sur la validation):

| Trial | `C` | `solver` | `class_weight` | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| **trial_10** (meilleur) | 0,1027 | `lbfgs` | `balanced` | 0,7495 | 0,5184 | 0,7914 | **0,6265** | 0,8360 |

- `trial_13` (`lbfgs`, C = 0,0912) et `trial_28` (`liblinear`, C = 0,0749) obtiennent exactement le même F1-score; Optuna retient le premier atteint, `trial_10`;
- `class_weight = balanced` est décisif: F1-score moyen de 0,62 contre 0,55 à 0,59 sans pondération, car la pondération compense le déséquilibre des classes (26,5 % de churn) et fait nettement monter le rappel;
- au-delà de C ≈ 0,01, le F1-score varie très peu: le modèle est peu sensible à la régularisation sur ce jeu de données.

Analyse de l'étude (serveur MLflow démarré, après l'optimisation):

```bash
python src/analyze_logistic_regression.py
```

Le script relit les runs de la dernière étude `study_LogisticRegression` avec `mlflow.search_runs`, affiche le top 5 des trials et le F1-score moyen par `class_weight` et `solver`, puis ajoute au run parent, dans le dossier `analysis/`: le tableau de tous les trials (`trials_logistic_regression.csv`), le F1-score en fonction de `C` (`f1_vs_C.png`) et les cinq métriques des meilleurs trials (`top_trials_metrics.png`).

> Remarques techniques (scikit-learn 1.10):
> - le paramètre `penalty` de `LogisticRegression` a été retiré: la pénalité L2 est appliquée par défaut. `penalty = "l2"` est donc seulement enregistré dans MLflow pour tracer l'espace de recherche de l'énoncé, sans être passé au modèle;
> - le paramètre `C` est déprécié au profit de `alpha`, son inverse (`alpha = 1 / C`). Le modèle reçoit `alpha = 1 / C`, ce qui donne exactement le même modèle; `C` reste l'hyperparamètre optimisé et enregistré, comme demandé;
> - le solveur `liblinear` est déprécié (`FutureWarning`) mais toujours fonctionnel: il est conservé car il fait partie de l'espace de recherche imposé, et l'avertissement est filtré.

## Modèle final et Model Registry

### Sélection du meilleur modèle

Le script `src/train_final_model.py` interroge MLflow (`search_runs`) et retient, parmi les child runs des deux études, celui qui a le meilleur F1-score de validation. Aucune valeur n'est codée en dur: les hyperparamètres et le type de modèle sont relus dans le run sélectionné.

| Étude | Meilleur trial | Accuracy | Precision | Recall | F1-score (validation) | ROC-AUC |
|---|---|---|---|---|---|---|
| Random Forest | trial_25 | 0,7587 | 0,5309 | 0,7807 | **0,6320** | 0,8376 |
| Logistic Regression | trial_10 | 0,7495 | 0,5184 | 0,7914 | 0,6265 | 0,8360 |

Le **Random Forest (trial_25)** est retenu: `n_estimators = 163`, `max_depth = 11`, `min_samples_split = 17`, `min_samples_leaf = 5`, `max_features = sqrt`, `class_weight = balanced`.

### Réentraînement, évaluation et enregistrement

Le script:
1. reconstruit le même `Pipeline` (prétraitement commun + classifieur) avec les hyperparamètres retenus (pour une Logistic Regression, `C` serait converti en `alpha = 1 / C`);
2. le réentraîne sur **train + validation** (80 % des données, 5 634 clients);
3. l'évalue sur le **jeu de test** (1 409 clients), jamais utilisé pendant l'optimisation;
4. enregistre un run `final_model`: hyperparamètres, run d'origine (`source_run_id`), F1 de validation, métriques de test préfixées `test_`, `plots/roc_curve_test.png`, `plots/confusion_matrix_test.png` et le modèle;
5. enregistre le modèle dans le **Model Registry** avec `mlflow.register_model(model_uri, name)` sous le nom `telco_churn_best_model`.

Résultats sur le jeu de test:

| Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| 0,7594 | 0,5320 | 0,7781 | **0,6319** | 0,8428 |

Le F1-score de test (0,6319) est quasi identique à celui de validation (0,6320): le modèle généralise bien et l'optimisation n'a pas sur-appris la validation. Le rappel de 0,78 signifie que 78 % des clients qui partent sont détectés.

### Procédure de reproduction

1. Installer l'environnement et placer le CSV dans `data/` (voir plus haut).
2. Premier terminal, à la racine du dépôt: `conda activate mlflow-env` puis `mlflow ui`.
3. Second terminal, à la racine du dépôt:

```bash
conda activate mlflow-env
python src/optimize_random_forest.py
python src/optimize_logistic_regression.py
python src/train_final_model.py
```

Le dernier script affiche le trial retenu, les métriques de test et la version enregistrée (`telco_churn_best_model`, version 1 au premier lancement; chaque nouveau lancement crée une nouvelle version).

Le modèle se consulte dans l'onglet **Models** de l'interface MLflow et se recharge ainsi:

```python
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco_churn_best_model/1")
predictions = model.predict(X_test)
```

> Remarques techniques (MLflow 3.18):
> - `register_model` reçoit `model_info.model_uri` renvoyé par `log_model` (forme `models:/m-...`): avec MLflow 3, le modèle n'est plus rangé dans les artéfacts du run, donc une URI `runs:/<run_id>/model` ne convient pas;
> - comme dans l'étude, le Random Forest est sauvegardé avec `skops_trusted_types = ["sklearn.tree._tree.Tree"]`.

> Reproductibilité entre machines: le `TPESampler` et les modèles sont seedés (`random_state = 42`), ce qui rend chaque étude reproductible sur une même machine. Entre plateformes, de petites différences numériques peuvent orienter TPE vers d'autres essais: sur le PC Windows de l'étudiante B et sur une machine Linux, l'étude Random Forest donne trial_28 (F1 0,6355), contre trial_25 (F1 0,6320) sur le Mac de l'étudiante A. La Logistic Regression donne en revanche exactement les mêmes résultats sur toutes les machines. Le serveur MLflow de référence du projet est celui de l'étudiante A: il contient les deux études, le run `final_model` et la version 1 de `telco_churn_best_model`.

## Travail collaboratif (Git)

- `main` reste stable: on n'y pousse jamais directement le travail d'un modèle;
- une branche par étudiante, nommée d'après son modèle, avec au moins trois commits significatifs (convention `type(portée): message`);
- intégration par **Pull Request** vers `main`, relue par la binôme avant le merge;
- `git fetch` puis `git rebase origin/main` pour rester à jour avec `main` avant d'ouvrir sa PR.
