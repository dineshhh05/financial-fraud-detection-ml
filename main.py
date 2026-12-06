from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data

from src.threshold import tune_threshold
from src.logistic_regression import tune_logistic_regression
from src.decision_tree import tune_decision_tree

from src.evaluation import evaluate_model
import pandas as pd
import os


X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(verbose=False)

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


# Verifying that the validation and testing datasets have not been altered
# print("\n#============ VALIDATION AND TESTING ============#\n")

# print("Validation class distribution:")
# print(y_val.value_counts())
# print("Validation shape:", X_val.shape)

# print("\nTesting class distribution:")
# print(y_test.value_counts())
# print("Testing shape:", X_test.shape)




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


# LOGISTIC REGRESSION SUMMARY
print("\n#============ LOGISTIC REGRESSION SUMMARY ============#\n")

print("Original data:")
print("Best C:", best_C_original)
print("Validation AP:", round(best_AP_original, 6))
print("Best threshold:", round(threshold_original, 6))
print("Validation F1:", round(f1_original, 6))

print("\nOversampled data:")
print("Best C:", best_C_over)
print("Validation AP:", round(best_AP_over, 6))
print("Best threshold:", round(threshold_over, 6))
print("Validation F1:", round(f1_over, 6))

print("\nUndersampled data:")
print("Best C:", best_C_under)
print("Validation AP:", round(best_AP_under, 6))
print("Best threshold:", round(threshold_under, 6))
print("Validation F1:", round(f1_under, 6))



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


# DECISION TREE SUMMARY
print("\n#============ DECISION TREE SUMMARY ============#\n")

print("Original data:")
print("Best hyperparameters:", dt_original_best_params)
print("Validation AP:", round(dt_original_best_ap, 6))
print("Best threshold:", round(dt_original_best_threshold, 6))
print("Optimized validation F1:", round(dt_original_best_f1, 6))
print("Training time:", round(dt_original_best_time, 6))

print("\nOversampled data:")
print("Best hyperparameters:", dt_over_best_params)
print("Validation AP:", round(dt_over_best_ap, 6))
print("Best threshold:", round(dt_over_best_threshold, 6))
print("Optimized validation F1:", round(dt_over_best_f1, 6))
print("Training time:", round(dt_over_best_time, 6))

print("\nUndersampled data:")
print("Best hyperparameters:", dt_under_best_params)
print("Validation AP:", round(dt_under_best_ap, 6))
print("Best threshold:", round(dt_under_best_threshold, 6))
print("Optimized validation F1:", round(dt_under_best_f1, 6))
print("Training time:", round(dt_under_best_time, 6))


# FINAL MODEL EVALUATION

models = [
    ("Logistic Regression", "Original", lr_original, threshold_original),
    ("Logistic Regression", "Oversampled", lr_over, threshold_over),
    ("Logistic Regression", "Undersampled", lr_under, threshold_under),
    ("Decision Tree", "Original", dt_original_best_model, dt_original_best_threshold),
    ("Decision Tree", "Oversampled", dt_over_best_model, dt_over_best_threshold),
    ("Decision Tree", "Undersampled", dt_under_best_model, dt_under_best_threshold)
]

evaluation_results = []

for model_name, scenario, model, optimized_threshold in models:

    # Save raw predictions for visualizations
    os.makedirs("results/predictions", exist_ok=True)

    y_prob = model.predict_proba(X_test)[:, 1]

    predictions_df = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "y_prob": y_prob,
        "y_pred_default": (y_prob >= 0.5).astype(int),
        "y_pred_optimized": (y_prob >= optimized_threshold).astype(int)
    })

    filename = model_name.replace(" ", "_") + "_" + scenario
    predictions_df.to_csv(
        f"results/predictions/{filename}.csv",
        index=False
    )

    thresholds = [
        ("Default", 0.5),
        ("Optimized", optimized_threshold)
    ]

    for threshold_type, threshold in thresholds:

        print("\n" + "=" * 60)
        print("Model:", model_name)
        print("Scenario:", scenario)
        print("Threshold Type:", threshold_type)
        print("=" * 60)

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

# Display final comparison table
print("\n" + "=" * 60)
print("FINAL EVALUATION RESULTS")
print("=" * 60)

print(evaluation_df.to_string(index=False))

# Save results
os.makedirs("results", exist_ok=True)

evaluation_df.to_csv(
    "results/final_evaluation.csv",
    index=False
)

print("\nEvaluation results saved successfully.")


