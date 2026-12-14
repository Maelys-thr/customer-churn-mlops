import os
import tempfile
import warnings

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from optuna.samplers import TPESampler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import DIRECTION, EXPERIMENT_NAME, N_TRIALS, RANDOM_STATE, TRACKING_URI
from evaluate import compute_metrics, save_confusion_matrix, save_roc_curve
from preprocessing import build_preprocessor, get_datasets

MODEL_NAME = "LogisticRegression"
STUDY_NAME = "study_LogisticRegression"

warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer column", category=UserWarning)
warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated", category=FutureWarning)

X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()


def objective(trial):
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        params = {
            "C": trial.suggest_float("C", 0.001, 100, log=True),
            "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
            "penalty": "l2",
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            "max_iter": 1000,
        }
        mlflow.log_params(params)

        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        alpha=1.0 / params["C"],
                        solver=params["solver"],
                        class_weight=params["class_weight"],
                        max_iter=params["max_iter"],
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = compute_metrics(y_val, y_pred, y_proba)

        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(sk_model=model, name="model", input_example=X_val.head(5))

        with tempfile.TemporaryDirectory() as tmp_dir:
            roc_path = os.path.join(tmp_dir, "roc_curve.png")
            cm_path = os.path.join(tmp_dir, "confusion_matrix.png")
            save_roc_curve(y_val, y_proba, roc_path, f"Courbe ROC - {MODEL_NAME} - trial {trial.number}")
            save_confusion_matrix(y_val, y_pred, cm_path, f"Matrice de confusion - {MODEL_NAME} - trial {trial.number}")
            mlflow.log_artifact(roc_path, artifact_path="plots")
            mlflow.log_artifact(cm_path, artifact_path="plots")

        trial.set_user_attr("run_id", child_run.info.run_id)

    return metrics["f1_score"]


def save_optimization_history(study, path):
    completed_trials = study.get_trials(deepcopy=False, states=[optuna.trial.TrialState.COMPLETE])
    numbers = [t.number for t in completed_trials]
    values = [t.value for t in completed_trials]
    best_so_far = [max(values[: i + 1]) for i in range(len(values))]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(numbers, values, marker="o", linestyle="", label="F1-score du trial")
    ax.plot(numbers, best_so_far, color="red", label="Meilleur F1-score atteint")
    ax.set_xlabel("Numéro du trial")
    ax.set_ylabel("F1-score (validation)")
    ax.set_title(f"Historique d'optimisation Optuna - {STUDY_NAME}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=STUDY_NAME):
        mlflow.log_params(
            {
                "n_trials": N_TRIALS,
                "direction": DIRECTION,
                "optimized_metric": "f1_score",
                "sampler": "TPESampler",
                "sampler_seed": RANDOM_STATE,
            }
        )

        study = optuna.create_study(study_name=STUDY_NAME, direction=DIRECTION, sampler=TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=N_TRIALS)

        mlflow.log_params(study.best_trial.params)
        mlflow.log_param("best_trial_number", study.best_trial.number)
        mlflow.log_metrics({"best_f1_score": study.best_value})
        mlflow.log_param("best_child_run_id", study.best_trial.user_attrs["run_id"])

        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = os.path.join(tmp_dir, "optimization_history.png")
            save_optimization_history(study, history_path)
            mlflow.log_artifact(history_path, artifact_path="optuna")

    print(f"Meilleur trial: {study.best_trial.number}")
    print(f"Meilleur F1-score (validation): {study.best_value:.4f}")
    print(f"Meilleurs hyperparamètres: {study.best_trial.params}")


if __name__ == "__main__":
    main()
