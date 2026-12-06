import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import precision_recall_curve, average_precision_score
import os

# Load final evaluation results
df = pd.read_csv("results/final_evaluation.csv")

# Create a folder to save visualizations
os.makedirs("results/visualizations", exist_ok=True)


# ============ CONFUSION MATRICES ============ #

for threshold_type in df["threshold_type"].unique():

    data = df[df["threshold_type"] == threshold_type]

    models = data["model"].unique()
    scenarios = ["Original", "Oversampled", "Undersampled"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for i, model in enumerate(models):
        for j, scenario in enumerate(scenarios):

            row = data[
                (data["model"] == model) &
                (data["scenario"] == scenario)
            ].iloc[0]

            # Construct confusion matrix
            cm = [
                [row["TN"], row["FP"]],
                [row["FN"], row["TP"]]
            ]

            display = ConfusionMatrixDisplay(
                confusion_matrix=__import__("numpy").array(cm, dtype=int),
                display_labels=["Legitimate", "Fraud"]
            )

            display.plot(
                ax=axes[i, j],
                cmap="Blues",
                values_format="d",
                colorbar=False
            )

            axes[i, j].set_title(
                f"{model}\n{scenario}\n"
                f"Threshold: {row['threshold']:.4f}"
            )

    fig.suptitle(
        f"Confusion Matrices - {threshold_type}",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        f"results/visualizations/confusion_matrix_{threshold_type}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("Confusion matrices saved successfully!")



# ============ ROC CURVES ============ #

plt.figure(figsize=(10, 8))

for model in df["model"].unique():
    for scenario in ["Original", "Oversampled", "Undersampled"]:

        filename = model.replace(" ", "_") + "_" + scenario
        predictions = pd.read_csv(
            f"results/predictions/{filename}.csv"
        )

        y_true = predictions["y_true"]
        y_prob = predictions["y_prob"]

        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)

        # Calculate area under the curve
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr, tpr,
            label=f"{model} - {scenario} (AUC = {roc_auc:.4f})"
        )


# Random classifier baseline
plt.plot([0, 1], [0, 1], linestyle="--", color="gray",
         label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/visualizations/roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("ROC curves saved successfully!")



# ============ PRECISION-RECALL CURVES ============ #

plt.figure(figsize=(10, 8))

for model in df["model"].unique():
    for scenario in ["Original", "Oversampled", "Undersampled"]:
        filename = model.replace(" ", "_") + "_" + scenario

        predictions = pd.read_csv(
            f"results/predictions/{filename}.csv"
        )

        y_true = predictions["y_true"]
        y_prob = predictions["y_prob"]

        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(
            y_true, y_prob
        )

        # Calculate average precision
        ap = average_precision_score(y_true, y_prob)

        plt.plot(
            recall, precision,
            label=f"{model} - {scenario} (AP = {ap:.4f})"
        )

# Random classifier baseline
baseline = y_true.mean()

plt.axhline(
    y=baseline,
    linestyle="--",
    color="gray",
    label=f"Random Classifier (AP = {baseline:.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves - Model Comparison")
plt.legend(loc="upper right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/visualizations/precision_recall_curves.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Precision-recall curves saved successfully!")