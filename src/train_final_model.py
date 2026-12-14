import os
import tempfile
import warnings

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import EXPERIMENT_NAME, RANDOM_STATE, TRACKING_URI
from evaluate import compute_metrics, save_confusion_matrix, save_roc_curve
from preprocessing import build_preprocessor, get_datasets

REGISTERED_MODEL_NAME = "telco_churn_best_model"
FINAL_RUN_NAME = "final_model"
SELECTION_METRIC = "f1_score"
STUDY_TO_MODEL = {
    "study_RandomForest": "RandomForest",
    "study_LogisticRegression": "LogisticRegression",
}
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]

warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column", category=UserWarning)
warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated", category=FutureWarning)


def parse_param(value):
    if value == "None":
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def find_best_trial(client, experiment_id):
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string="attributes.run_name LIKE 'trial_%' AND attributes.status = 'FINISHED'",
        order_by=[f"metrics.{SELECTION_METRIC} DESC", "attributes.start_time ASC"],
    )
    for run in runs:
        parent_id = run.data.tags.get("mlflow.parentRunId")
        if parent_id is None or SELECTION_METRIC not in run.data.metrics:
            continue
        study_name = client.get_run(parent_id).info.run_name
        if study_name in STUDY_TO_MODEL:
            return run, study_name
    raise RuntimeError("Aucun trial terminé trouvé dans les études Optuna.")


def build_classifier(model_type, params):
    if model_type == "RandomForest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return LogisticRegression(
        alpha=1.0 / params["C"],
        solver=params["solver"],
        class_weight=params["class_weight"],
        max_iter=params["max_iter"],
        random_state=RANDOM_STATE,
    )


def main():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    best_run, study_name = find_best_trial(client, experiment.experiment_id)
    model_type = STUDY_TO_MODEL[study_name]
    params = {key: parse_param(value) for key, value in best_run.data.params.items()}
    best_val_f1 = best_run.data.metrics[SELECTION_METRIC]

    print(f"Meilleur trial: {best_run.info.run_name} de {study_name} (run {best_run.info.run_id})")
    print(f"F1-score de validation: {best_val_f1:.4f}")
    print(f"Hyperparamètres: {params}")

    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", build_classifier(model_type, params)),
        ]
    )
    model.fit(X_train_val, y_train_val)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_pred, y_proba)

    with mlflow.start_run(run_name=FINAL_RUN_NAME) as final_run:
        mlflow.log_params(params)
        mlflow.log_params(
            {
                "model_type": model_type,
                "source_study": study_name,
                "source_trial": best_run.info.run_name,
                "source_run_id": best_run.info.run_id,
                "train_size": len(X_train_val),
                "test_size": len(X_test),
            }
        )
        mlflow.log_metric("val_f1_score", best_val_f1)
        mlflow.log_metrics({f"test_{name}": value for name, value in test_metrics.items()})

        with tempfile.TemporaryDirectory() as tmp_dir:
            roc_path = os.path.join(tmp_dir, "roc_curve_test.png")
            cm_path = os.path.join(tmp_dir, "confusion_matrix_test.png")
            save_roc_curve(y_test, y_proba, roc_path, f"Courbe ROC - {model_type} final - test")
            save_confusion_matrix(y_test, y_pred, cm_path, f"Matrice de confusion - {model_type} final - test")
            mlflow.log_artifact(roc_path, artifact_path="plots")
            mlflow.log_artifact(cm_path, artifact_path="plots")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test.head(5),
            skops_trusted_types=SKOPS_TRUSTED_TYPES if model_type == "RandomForest" else None,
        )

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=REGISTERED_MODEL_NAME,
        tags={"model_type": model_type, "source_trial": best_run.info.run_name},
    )

    print("Métriques sur le jeu de test:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Run final: {final_run.info.run_id}")
    print(f"Modèle enregistré: {registered.name}, version {registered.version}")


if __name__ == "__main__":
    main()
