import os
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient

from config import EXPERIMENT_NAME, TRACKING_URI

STUDY_NAME = "study_LogisticRegression"
METRICS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
PARAMS = ["C", "solver", "class_weight"]
TOP_N = 5


def get_study_runs(client):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    parents = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{STUDY_NAME}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if parents.empty:
        raise SystemExit(f"Aucun run {STUDY_NAME} dans l'expérimentation {EXPERIMENT_NAME}")
    parent_run_id = parents.loc[0, "run_id"]

    children = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
    )
    trials = pd.DataFrame(
        {
            "trial": children["tags.mlflow.runName"].str.replace("trial_", "").astype(int),
            "run_id": children["run_id"],
            "C": children["params.C"].astype(float),
            "solver": children["params.solver"],
            "class_weight": children["params.class_weight"],
        }
    )
    for metric in METRICS:
        trials[metric] = children[f"metrics.{metric}"]
    return parent_run_id, trials.sort_values("trial").reset_index(drop=True)


def top_trials(trials, n=TOP_N):
    return trials.sort_values(["f1_score", "trial"], ascending=[False, True]).head(n).reset_index(drop=True)


def save_f1_vs_c(trials, path):
    colors = {"balanced": "tab:orange", "None": "tab:blue"}
    markers = {"lbfgs": "o", "liblinear": "s"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for (class_weight, solver), group in trials.groupby(["class_weight", "solver"]):
        ax.scatter(
            group["C"],
            group["f1_score"],
            color=colors.get(class_weight, "tab:grey"),
            marker=markers.get(solver, "^"),
            s=60,
            alpha=0.8,
            label=f"class_weight={class_weight}, solver={solver}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("C (échelle logarithmique)")
    ax.set_ylabel("F1-score (validation)")
    ax.set_title(f"F1-score en fonction de C - {STUDY_NAME}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_top_metrics(top, path):
    width = 0.8 / len(top)
    positions = range(len(METRICS))

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in top.iterrows():
        ax.bar(
            [p + i * width for p in positions],
            [row[m] for m in METRICS],
            width=width,
            label=f"trial_{row['trial']}",
        )
    ax.set_xticks([p + width * (len(top) - 1) / 2 for p in positions])
    ax.set_xticklabels(METRICS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (validation)")
    ax.set_title(f"Métriques des {len(top)} meilleurs trials - {STUDY_NAME}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(top))
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    mlflow.set_tracking_uri(uri=TRACKING_URI)
    client = MlflowClient()

    parent_run_id, trials = get_study_runs(client)
    top = top_trials(trials)

    pd.set_option("display.width", 200)
    print(f"Étude {STUDY_NAME} (run parent {parent_run_id}): {len(trials)} trials")
    print(f"\nTop {TOP_N} des trials (F1-score de validation):")
    print(top[["trial"] + PARAMS + METRICS].round(4).to_string(index=False))
    print("\nF1-score moyen par class_weight et solver:")
    print(trials.groupby(["class_weight", "solver"])["f1_score"].agg(["count", "mean", "max"]).round(4).to_string())

    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = os.path.join(tmp_dir, "trials_logistic_regression.csv")
        f1_c_path = os.path.join(tmp_dir, "f1_vs_C.png")
        top_path = os.path.join(tmp_dir, "top_trials_metrics.png")

        trials.to_csv(csv_path, index=False)
        save_f1_vs_c(trials, f1_c_path)
        save_top_metrics(top, top_path)

        for path in [csv_path, f1_c_path, top_path]:
            client.log_artifact(parent_run_id, path, artifact_path="analysis")

    print("\nArtéfacts enregistrés dans le run parent, dossier analysis/")


if __name__ == "__main__":
    main()
