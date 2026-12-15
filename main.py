from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data

from src.threshold import tune_threshold, tune_threshold_by_far
from src.logistic_regression import tune_logistic_regression
from src.decision_tree import tune_decision_tree
from src.random_forest import tune_random_forest

from src.evaluation import evaluate_model
import pandas as pd
import os


X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(verbose=False, nrows=1_048_575)

print("\n#============ ORIGINAL TRAINING DATA ============#\n")

print("Class distribution:")
print(y_train.value_counts())

print("\nClass distribution (%):")
print(y_train.value_counts(normalize=True) * 100)

print("\nDataset shape:")
print(X_train.shape)


# OVERSAMPLING DATA
X_over, y_over = oversample_data(X_train, y_train)

print("\n#============ AFTER OVERSAMPLING ============#\n")

print("Class distribution:")
print(y_over.value_counts())

print("\nClass distribution (%):")
print(y_over.value_counts(normalize=True) * 100)

print("\nDataset shape:")
print(X_over.shape)

print("\nSampling ratio:")
print(y_over.value_counts()[1] / y_over.value_counts()[0])

# UNDERSAMPLING DATA
X_under, y_under = undersample_data(X_train, y_train)

print("\n#============ AFTER UNDERSAMPLING ============#\n")

print("Class distribution:")
print(y_under.value_counts())

print("\nClass distribution (%):")
print(y_under.value_counts(normalize=True) * 100)

print("\nDataset shape:")
print(X_under.shape)

print("\nSampling ratio:")
print(y_under.value_counts()[1] / y_under.value_counts()[0])


# LOGISTIC REGRESSION - ORIGINAL DATA
print("\n#============ LOGISTIC REGRESSION - ORIGINAL DATA ============#\n")

print("Hyperparameter tuning:")
lr_original, best_C_original, best_AP_original = tune_logistic_regression(
    X_train, y_train, X_val, y_val
)

print("\nClassification threshold tuning:")
threshold_original, f1_original = tune_threshold(
    lr_original, X_val, y_val
)


# LOGISTIC REGRESSION - OVERSAMPLED DATA
print("\n#============ LOGISTIC REGRESSION - OVERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")
lr_over, best_C_over, best_AP_over = tune_logistic_regression(
    X_over, y_over, X_val, y_val
)

print("\nClassification threshold tuning:")
threshold_over, f1_over = tune_threshold(
    lr_over, X_val, y_val
)


# LOGISTIC REGRESSION - UNDERSAMPLED DATA
print("\n#============ LOGISTIC REGRESSION - UNDERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")
lr_under, best_C_under, best_AP_under = tune_logistic_regression(
    X_under, y_under, X_val, y_val
)

print("\nClassification threshold tuning:")
threshold_under, f1_under = tune_threshold(
    lr_under, X_val, y_val
)

# DECISION TREE - ORIGINAL DATA
print("\n#============ DECISION TREE - ORIGINAL DATA ============#\n")

print("Hyperparameter tuning:")
(
    dt_original_best_model,
    dt_original_best_params,
    dt_original_best_ap,
    dt_original_best_time,
    dt_original_tuning_results
) = tune_decision_tree(
    X_train, y_train, X_val, y_val
)

print("\nClassification threshold tuning:")
dt_original_best_threshold, dt_original_best_f1 = tune_threshold(
    dt_original_best_model, X_val, y_val
)



# DECISION TREE - OVERSAMPLED DATA
print("\n#============ DECISION TREE - OVERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")

(
    dt_over_best_model,
    dt_over_best_params,
    dt_over_best_ap,
    dt_over_best_time,
    dt_over_tuning_results
) = tune_decision_tree(
    X_over, y_over, X_val, y_val
)

print("\nClassification threshold tuning:")

dt_over_best_threshold, dt_over_best_f1 = tune_threshold(
    dt_over_best_model, X_val, y_val
)



# DECISION TREE - UNDERSAMPLED DATA
print("\n#============ DECISION TREE - UNDERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")
(
    dt_under_best_model,
    dt_under_best_params,
    dt_under_best_ap,
    dt_under_best_time,
    dt_under_tuning_results
) = tune_decision_tree(
    X_under, y_under, X_val, y_val
)

print("\nClassification threshold tuning:")
dt_under_best_threshold, dt_under_best_f1 = tune_threshold(
    dt_under_best_model, X_val, y_val
)


# RANDOM FOREST - ORIGINAL DATA
print("\n#============ RANDOM FOREST - ORIGINAL DATA ============#\n")

print("Hyperparameter tuning:")

(
    rf_original_best_model,
    rf_original_best_params,
    rf_original_best_ap,
    rf_original_best_time,
    rf_original_tuning_results
) = tune_random_forest(
    X_train, y_train, X_val, y_val
)

print("\nClassification threshold tuning:")

rf_original_best_threshold, rf_original_best_f1 = tune_threshold(
    rf_original_best_model, X_val, y_val
)


# RANDOM FOREST - OVERSAMPLED DATA
print("\n#============ RANDOM FOREST - OVERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")

(
    rf_over_best_model,
    rf_over_best_params,
    rf_over_best_ap,
    rf_over_best_time,
    rf_over_tuning_results
) = tune_random_forest(
    X_over, y_over, X_val, y_val
)

print("\nClassification threshold tuning:")

rf_over_best_threshold, rf_over_best_f1 = tune_threshold(
    rf_over_best_model, X_val, y_val
)


# RANDOM FOREST - UNDERSAMPLED DATA
print("\n#============ RANDOM FOREST - UNDERSAMPLED DATA ============#\n")

print("Hyperparameter tuning:")

(
    rf_under_best_model,
    rf_under_best_params,
    rf_under_best_ap,
    rf_under_best_time,
    rf_under_tuning_results
) = tune_random_forest(
    X_under, y_under, X_val, y_val
)

print("\nClassification threshold tuning:")

rf_under_best_threshold, rf_under_best_f1 = tune_threshold(
    rf_under_best_model, X_val, y_val
)


print("\n#============================================================#")
print("#================== FINAL MODEL EVALUATION ==================#")
print("#============================================================#\n")


# FINAL MODEL EVALUATION


models = [
    ("Logistic Regression", "Original", lr_original, threshold_original),
    ("Logistic Regression", "Oversampled", lr_over, threshold_over),
    ("Logistic Regression", "Undersampled", lr_under, threshold_under),

    ("Decision Tree", "Original", dt_original_best_model, dt_original_best_threshold),
    ("Decision Tree", "Oversampled", dt_over_best_model, dt_over_best_threshold),
    ("Decision Tree", "Undersampled", dt_under_best_model, dt_under_best_threshold),

    ("Random Forest", "Original", rf_original_best_model, rf_original_best_threshold),
    ("Random Forest", "Oversampled", rf_over_best_model, rf_over_best_threshold),
    ("Random Forest", "Undersampled", rf_under_best_model, rf_under_best_threshold)
]


# FAR-BASED THRESHOLD OPTIMIZATION

print("\n#============ FAR-BASED THRESHOLD OPTIMIZATION ============#\n")

PRIMARY_FAR_LIMIT = 0.10
far_limits = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
far_results = []

for model_name, scenario, model, optimized_threshold in models:

    print("\nModel:", model_name)
    print("Scenario:", scenario)

    for max_far in far_limits:

        threshold, recall, far = tune_threshold_by_far(
            model, X_val, y_val, max_far=max_far
        )

        far_results.append({
            "model": model_name,
            "scenario": scenario,
            "max_far": max_far,
            "threshold": threshold,
            "validation_recall": recall,
            "validation_far": far,
            "validation_precision": 1 - far if far is not None else None
        })


far_df = pd.DataFrame(far_results)

print("\n#============ VALIDATION FAR COMPARISON ============#\n")

print(far_df.to_string(index=False))

os.makedirs("results", exist_ok=True)

far_df.to_csv(
    "results/validation_far_comparison.csv",
    index=False
)



evaluation_results = []

os.makedirs("results/revised/predictions", exist_ok=True)

for model_name, scenario, model, optimized_threshold in models:

    # Retrieve the threshold selected under the primary FAR limit
    far_row = far_df[
        (far_df["model"] == model_name) &
        (far_df["scenario"] == scenario) &
        (far_df["max_far"] == PRIMARY_FAR_LIMIT)
    ].iloc[0]

    far_threshold = far_row["threshold"]

    # Predict fraud probabilities on the test set
    y_prob = model.predict_proba(X_test)[:, 1]

    predictions_df = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "y_prob": y_prob,
        "y_pred_default": (y_prob >= 0.5).astype(int),
        "y_pred_optimized": (
            y_prob >= optimized_threshold
        ).astype(int)
    })

    thresholds = [
        ("Default", 0.5),
        ("F1 Optimized", optimized_threshold)
    ]

    # Include FAR-constrained threshold if one exists
    if pd.notna(far_threshold):

        predictions_df["y_pred_far"] = (
            y_prob >= far_threshold
        ).astype(int)

        thresholds.append(
            ("FAR Constrained", far_threshold)
        )

    else:

        predictions_df["y_pred_far"] = pd.NA

        print(
            f"\n{model_name} - {scenario}: "
            f"No valid threshold for FAR <= "
            f"{PRIMARY_FAR_LIMIT:.0%}"
        )

    # Export raw predictions
    filename = model_name.replace(" ", "_") + "_" + scenario

    predictions_df.to_csv(
        f"results/revised/predictions/{filename}.csv",
        index=False
    )

    # Evaluate each available threshold
    for threshold_type, threshold in thresholds:

        print("\n" + "#" + "=" * 60 + "#")
        print("Model:", model_name)
        print("Scenario:", scenario)
        print("Threshold Type:", threshold_type)
        print("#" + "=" * 60 + "#")

        result = evaluate_model(
            model, X_test, y_test, threshold
        )

        evaluation_results.append({
            "model": model_name,
            "scenario": scenario,
            "threshold_type": threshold_type,
            **result
        })


# Convert evaluation results into a DataFrame
evaluation_df = pd.DataFrame(evaluation_results)

print("\n" + "=" * 60)
print("FINAL EVALUATION RESULTS")
print("=" * 60)

print(evaluation_df.to_string(index=False))

evaluation_df.to_csv(
    "results/revised/final_evaluation.csv",
    index=False
)

print("\nEvaluation results saved successfully.")
