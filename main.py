from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data
from src.random_forest import tune_random_forest
from src.gradient_boosting import tune_gradient_boosting
from src.evaluation import evaluate_model

import pandas as pd
import os


# EXPERIMENT CONFIGURATION

MAX_FAR = 0.10
RESULTS_DIR = "results/recall_optimized"

os.makedirs(f"{RESULTS_DIR}/predictions", exist_ok=True)


# DATA PREPROCESSING

X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
    verbose=False,
    nrows=1_048_575
)


# RESAMPLING

X_over, y_over = oversample_data(X_train, y_train)

X_under, y_under = undersample_data(X_train, y_train)


# TRAINING SCENARIOS

scenarios = [
    ("Original", X_train, y_train),
    ("Oversampled", X_over, y_over),
    ("Undersampled", X_under, y_under)
]


# CLASSIFICATION MODELS

algorithms = [
    ("Random Forest", tune_random_forest),
    ("Gradient Boosting", tune_gradient_boosting)
]


# MODEL TRAINING AND SELECTION

selected_models = []
tuning_results = []
best_configurations = []

for model_name, tune_model in algorithms:

    for scenario, X_data, y_data in scenarios:

        print("\n" + "=" * 70)
        print(f"{model_name.upper()} - {scenario.upper()}")
        print("=" * 70)

        print("\nTraining class distribution:")
        print(y_data.value_counts())

        model, best_result, results = tune_model(
            X_data,
            y_data,
            X_val,
            y_val,
            max_far=MAX_FAR
        )

        selected_models.append(
            (
                model_name,
                scenario,
                model,
                best_result["threshold"]
            )
        )

        best_configurations.append({
            "model": model_name,
            "scenario": scenario,
            **best_result
        })

        for result in results:

            tuning_results.append({
                "model": model_name,
                "scenario": scenario,
                **result
            })


# SAVE VALIDATION RESULTS

tuning_df = pd.DataFrame(tuning_results)

tuning_df.to_csv(
    f"{RESULTS_DIR}/hyperparameter_tuning.csv",
    index=False
)

best_df = pd.DataFrame(best_configurations)

best_df.to_csv(
    f"{RESULTS_DIR}/best_configurations.csv",
    index=False
)

print("\nBEST VALIDATION CONFIGURATIONS\n")

print(best_df.to_string(index=False))


# FINAL TEST EVALUATION

evaluation_results = []

for model_name, scenario, model, optimized_threshold in selected_models:

    y_prob = model.predict_proba(X_test)[:, 1]

    predictions_df = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "y_prob": y_prob,
        "y_pred_default": (y_prob >= 0.5).astype(int)
    })

    thresholds = [
        ("Default", 0.5)
    ]

    if optimized_threshold is not None:

        thresholds.append(
            ("Optimized", optimized_threshold)
        )

        predictions_df["y_pred_optimized"] = (
            y_prob >= optimized_threshold
        ).astype(int)

    else:

        predictions_df["y_pred_optimized"] = pd.NA

        print(
            f"\n{model_name} - {scenario}: "
            "No feasible FAR-constrained threshold."
        )


    # SAVE RAW PREDICTIONS

    filename = model_name.replace(" ", "_") + "_" + scenario

    predictions_df.to_csv(
        f"{RESULTS_DIR}/predictions/{filename}.csv",
        index=False
    )


    # EVALUATE THRESHOLDS

    for threshold_type, threshold in thresholds:

        print("\n" + "=" * 70)
        print(f"Model: {model_name}")
        print(f"Scenario: {scenario}")
        print(f"Threshold type: {threshold_type}")
        print("=" * 70)

        result = evaluate_model(
            model,
            X_test,
            y_test,
            threshold
        )

        evaluation_results.append({
            "model": model_name,
            "scenario": scenario,
            "threshold_type": threshold_type,
            **result
        })


# SAVE FINAL EVALUATION

evaluation_df = pd.DataFrame(evaluation_results)

evaluation_df.to_csv(
    f"{RESULTS_DIR}/final_evaluation.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL EVALUATION RESULTS")
print("=" * 70)

print(evaluation_df.to_string(index=False))

print("\nAll results saved successfully.")
