import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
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



