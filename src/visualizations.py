import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay
)


RESULTS_DIR = "results"
PREDICTIONS_DIR = f"{RESULTS_DIR}/predictions"
OUTPUT_DIR = f"{RESULTS_DIR}/visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)


models = ["Decision Tree", "Random Forest"]

scenarios = ["Original", "Oversampled", "Undersampled"]

colors = {
    "Original": "tab:blue",
    "Oversampled": "tab:orange",
    "Undersampled": "tab:green"
}


# LOAD RESULTS

evaluation_df = pd.read_csv(
    f"{RESULTS_DIR}/final_evaluation.csv"
)

predictions = {}

for model in models:

    for scenario in scenarios:

        filename = model.replace(" ", "_") + "_" + scenario

        predictions[(model, scenario)] = pd.read_csv(
            f"{PREDICTIONS_DIR}/{filename}.csv"
        )


# 1. PRECISION-RECALL CURVES

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True
)

for ax, model in zip(axes, models):

    for scenario in scenarios:

        data = predictions[(model, scenario)]

        precision, recall, _ = precision_recall_curve(
            data["y_true"], data["y_prob"]
        )

        ap = average_precision_score(
            data["y_true"], data["y_prob"]
        )

        ax.step(
            recall,
            precision,
            where="post",
            color=colors[scenario],
            label=f"{scenario} (AP = {ap:.4f})"
        )

        # Mark the optimized operating point
        selected = evaluation_df[
            (evaluation_df["model"] == model) &
            (evaluation_df["scenario"] == scenario) &
            (evaluation_df["threshold_type"] == "Optimized")
        ]

        if not selected.empty:

            ax.scatter(
                selected.iloc[0]["recall"],
                selected.iloc[0]["precision"],
                color=colors[scenario],
                edgecolor="black",
                zorder=5
            )

    prevalence = data["y_true"].mean()

    ax.axhline(
        prevalence,
        color="gray",
        linestyle="--",
        label="Random baseline"
    )

    ax.set_title(model)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.2)

fig.suptitle("Precision-Recall Curves — Test Set")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/precision_recall_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# 2. ROC CURVES

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True
)

for ax, model in zip(axes, models):

    for scenario in scenarios:

        data = predictions[(model, scenario)]

        fpr, tpr, _ = roc_curve(
            data["y_true"], data["y_prob"]
        )

        auc = roc_auc_score(
            data["y_true"], data["y_prob"]
        )

        ax.plot(
            fpr,
            tpr,
            color=colors[scenario],
            label=f"{scenario} (AUC = {auc:.4f})"
        )

    ax.plot(
        [0, 1], [0, 1],
        color="gray",
        linestyle="--",
        label="Random baseline"
    )

    ax.set_title(model)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

fig.suptitle("ROC Curves — Test Set")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# 3. VALIDATION RECALL VS FAR

# Extract the validation table from the saved experiment output
with open(f"{RESULTS_DIR}/experiment_results.txt") as file:

    log = file.read()

section = log.split(
    "========== VALIDATION RECALL VS FAR =========="
)[1].split(
    "Values represent the minimum achievable FAR"
)[0]

recall_targets = [50, 60, 70, 80, 90]

validation_far = {}

current_model = None

for line in section.splitlines():

    match = re.match(
        r"^\s*(?:(Decision Tree|Random Forest)\s+)?"
        r"(Original|Oversampled|Undersampled)\s+(.+)$",
        line
    )

    if match:

        model, scenario, values = match.groups()

        if model is not None:
            current_model = model

        validation_far[(current_model, scenario)] = [
            float(value) for value in values.split()
        ]


fig, axes = plt.subplots(
    1, 2, figsize=(13, 5), sharey=True
)

for ax, model in zip(axes, models):

    for scenario in scenarios:

        ax.plot(
            recall_targets,
            validation_far[(model, scenario)],
            marker="o",
            color=colors[scenario],
            label=scenario
        )

    ax.axvline(
        50,
        color="gray",
        linestyle="--",
        label="Selected recall target"
    )

    ax.set_title(model)
    ax.set_xlabel("Target Recall (%)")
    ax.set_ylabel("Minimum False Alert Rate (%)")
    ax.set_xticks(recall_targets)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.2)

fig.suptitle("Recall vs Minimum FAR — Validation Set")

fig.tight_layout()

fig.savefig(
    f"{OUTPUT_DIR}/recall_far_tradeoff.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# 4 AND 5. CONFUSION MATRICES

for strategy in ["Default", "Optimized"]:

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9)
    )

    for i, model in enumerate(models):

        for j, scenario in enumerate(scenarios):

            ax = axes[i, j]

            row = evaluation_df[
                (evaluation_df["model"] == model) &
                (evaluation_df["scenario"] == scenario) &
                (evaluation_df["threshold_type"] == strategy)
            ].iloc[0]

            matrix = np.array([
                [int(row["TN"]), int(row["FP"])],
                [int(row["FN"]), int(row["TP"])]
            ])

            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=["Legitimate", "Fraud"]
            )

            display.plot(
                ax=ax,
                cmap="Blues",
                values_format=",d",
                colorbar=False
            )

            ax.set_title(
                f"{model} — {scenario}\n"
                f"Threshold: {row['threshold']:.4f}"
            )

    fig.suptitle(
        f"Confusion Matrices — {strategy} Thresholds"
    )

    fig.tight_layout()

    fig.savefig(
        f"{OUTPUT_DIR}/confusion_matrices_"
        f"{strategy.lower()}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


print("All 5 visualizations generated successfully.")
print(f"Saved to {OUTPUT_DIR}/")