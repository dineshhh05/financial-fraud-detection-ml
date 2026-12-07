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

        plt.step(
            recall, precision,
            where="post",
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


# ============ PERFORMANCE COMPARISON ============ #

for threshold_type in ["Default", "Optimized"]:

    data = df[df["threshold_type"] == threshold_type].copy()

    data["configuration"] = (
        data["model"] + "\n" + data["scenario"]
    )

    ax = data.set_index("configuration")[
        ["precision", "recall", "f1"]
    ].plot(
        kind="bar",
        figsize=(14, 7),
        color=["#6495ED", "#FFA07A", "#66CDAA"],
        width=0.75
    )

    plt.title(f"Model Performance - {threshold_type} Threshold")
    plt.xlabel("Model and Sampling Scenario")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.ylim(0, 1)
    plt.legend(["Precision", "Recall", "F1 Score"])
    plt.grid(axis="y", alpha=0.3)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)

    plt.tight_layout()

    plt.savefig(
        f"results/visualizations/performance_{threshold_type}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
print("Performance comparison graphs saved successfully!")



# ============ THRESHOLD COMPARISON ============ #
comparison = df.pivot(
    index=["model", "scenario"],
    columns="threshold_type",
    values="f1"
)

comparison.index = [
    f"{model}\n{scenario}"
    for model, scenario in comparison.index
]

ax = comparison[["Default", "Optimized"]].plot(
    kind="bar",
    figsize=(14, 7),
    color=["#A0AEC0", "#9370DB"],
    width=0.7
)

plt.title("Impact of Threshold Optimization on F1 Score")
plt.xlabel("Model and Sampling Scenario")
plt.ylabel("F1 Score")
plt.xticks(rotation=0)
plt.ylim(0, 1)
plt.grid(axis="y", alpha=0.3)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=9)

plt.tight_layout()

plt.savefig(
    "results/visualizations/threshold_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print("Threshold comparison graph saved successfully!")

# ============ PERFORMANCE HEATMAP ============ #

data = df[df["threshold_type"] == "Optimized"].copy()

data["configuration"] = (
    data["model"] + " - " + data["scenario"]
)

metrics = ["precision", "recall", "f1", "average_precision"]

heatmap_data = data[metrics].to_numpy()

fig, ax = plt.subplots(figsize=(10, 7))

heatmap = ax.imshow(
    heatmap_data,
    cmap="Greens",
    vmin=0,
    vmax=1,
    aspect="auto"
)

ax.set_xticks(range(len(metrics)))
ax.set_xticklabels([
    "Precision", "Recall", "F1 Score", "Average Precision"
])

ax.set_yticks(range(len(data)))
ax.set_yticklabels(data["configuration"])

# Display values inside each cell
for i in range(len(data)):
    for j in range(len(metrics)):

        value = heatmap_data[i, j]

        ax.text(
            j, i, f"{value:.3f}",
            ha="center",
            va="center",
            color="white" if value > 0.5 else "black"
        )

fig.colorbar(heatmap, ax=ax, label="Score")

plt.title("Model Performance Heatmap - Optimized Thresholds")
plt.tight_layout()

plt.savefig(
    "results/visualizations/performance_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print("Performance heatmap saved successfully!")



# ============ DETECTED VS MISSED FRAUD ============ #

data = df[df["threshold_type"] == "Optimized"].copy()

data["configuration"] = (
    data["model"] + " - " + data["scenario"]
)

fig, ax = plt.subplots(figsize=(12, 7))

# Detected fraudulent transactions
detected = ax.barh(
    data["configuration"],
    data["TP"],
    color="#31966B",
    label="Detected Fraud"
)

# Missed fraudulent transactions
missed = ax.barh(
    data["configuration"],
    data["FN"],
    left=data["TP"],
    color="#DC7777",
    label="Missed Fraud"
)

# Display transaction counts inside bars
ax.bar_label(
    detected,
    label_type="center",
    color="white",
    fontsize=10
)

ax.bar_label(
    missed,
    label_type="center",
    color="white",
    fontsize=10
)

ax.invert_yaxis()

plt.title("Detected vs. Missed Fraud - Optimized Thresholds")
plt.xlabel("Number of Fraudulent Transactions")
plt.ylabel("Model and Sampling Scenario")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
           ncol=2)

plt.tight_layout()

plt.savefig(
    "results/visualizations/detected_vs_missed_fraud.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print("Fraud detection comparison saved successfully!")