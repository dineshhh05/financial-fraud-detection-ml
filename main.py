from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data
from src.decision_tree import tune_decision_tree
from src.random_forest import tune_random_forest
from src.threshold import (
    get_threshold_curve,
    analyze_thresholds,
    select_threshold
)
from src.evaluation import evaluate_model

import pandas as pd
import os


RESULTS_DIR = "results/final"

os.makedirs(f"{RESULTS_DIR}/predictions", exist_ok=True)


# DATA PREPROCESSING

X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data(
    verbose=False,
    nrows=1_048_575
)


# RESAMPLING

X_over, y_over = oversample_data(X_train, y_train)
X_under, y_under = undersample_data(X_train, y_train)

scenarios = [
    ("Original", X_train, y_train),
    ("Oversampled", X_over, y_over),
    ("Undersampled", X_under, y_under)
]

algorithms = [
    ("Decision Tree", tune_decision_tree),
    ("Random Forest", tune_random_forest)
]


# MODEL TRAINING

selected_models = []
tuning_results = []
best_configurations = []
threshold_results = []
validation_curves = []

for model_name, tune_model in algorithms:

    for scenario, X_data, y_data in scenarios:

        print(f"\n========== {model_name} | {scenario} ==========")

        model, best_result, results = tune_model(
            X_data, y_data, X_val, y_val
        )

        print(f"Candidates evaluated: {len(results)}")
        
        # Display all hyperparameter candidates
        candidate_df = pd.DataFrame(results)

        # Mark the selected candidate
        candidate_df["selected"] = [
            "BEST" if result is best_result else ""
            for result in results
        ]

        # Sort candidates by validation AP
        candidate_df = candidate_df.sort_values(
            by="validation_ap",
            ascending=False,
            kind="stable"
        )

        print("\nHyperparameter comparison:")
        print(candidate_df.round(6).to_string(index=False))

        # Display selected configuration
        print("\nSelected configuration:")

        for key, value in best_result.items():

            if key == "validation_ap":
                print(f"{key}: {value:.6f}")

            elif key == "training_time":
                print(f"{key}: {value:.4f}s")

            else:
                print(f"{key}: {value}")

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

        # Analyze validation precision-recall curve
        y_val_prob = model.predict_proba(X_val)[:, 1]

        curve = get_threshold_curve(y_val, y_val_prob)

        analysis = analyze_thresholds(curve)

        threshold_results.append(
            analysis.assign(
                model=model_name,
                scenario=scenario
            )
        )

        validation_curves.append(
            curve.assign(
                model=model_name,
                scenario=scenario
            )
        )

        selected_models.append(
            (model_name, scenario, model, curve)
        )


# SAVE TRAINING AND VALIDATION RESULTS

pd.DataFrame(tuning_results).to_csv(
    f"{RESULTS_DIR}/hyperparameter_tuning.csv",
    index=False
)

pd.DataFrame(best_configurations).to_csv(
    f"{RESULTS_DIR}/best_configurations.csv",
    index=False
)

threshold_df = pd.concat(
    threshold_results, ignore_index=True
)

threshold_df.to_csv(
    f"{RESULTS_DIR}/threshold_analysis.csv",
    index=False
)

pd.concat(validation_curves, ignore_index=True).to_csv(
    f"{RESULTS_DIR}/validation_curves.csv",
    index=False
)


# DISPLAY RECALL VS FAR TRADE-OFF

print("\n========== VALIDATION RECALL VS FAR ==========\n")

far_table = threshold_df.pivot(
    index=["model", "scenario"],
    columns="target_recall",
    values="false_alert_rate"
)

far_table = far_table * 100

far_table.columns = [
    f"{target:.0%} Recall"
    for target in far_table.columns
]

print(far_table.round(2).to_string())

print("\nValues represent the minimum achievable FAR (%).")


# SELECT A COMMON RECALL TARGET

while True:

    try:

        target = int(input(
            "\nSelect target recall (50, 60, 70, 80, 90): "
        ))

        if target in [50, 60, 70, 80, 90]:
            break

    except ValueError:
        pass

    print("Please enter a valid recall target.")

TARGET_RECALL = target / 100

print(f"\nSelected recall target: {TARGET_RECALL:.0%}")


# SELECT THRESHOLDS USING VALIDATION DATA

final_models = []
threshold_selections = []

for model_name, scenario, model, curve in selected_models:

    best = select_threshold(curve, TARGET_RECALL)

    optimized_threshold = (
        best["threshold"] if best is not None else None
    )

    threshold_selections.append({
        "model": model_name,
        "scenario": scenario,
        "target_recall": TARGET_RECALL,
        "feasible": best is not None,
        **(best if best is not None else {})
    })

    final_models.append(
        (model_name, scenario, model, optimized_threshold)
    )

pd.DataFrame(threshold_selections).to_csv(
    f"{RESULTS_DIR}/selected_thresholds.csv",
    index=False
)


# FINAL TEST EVALUATION

evaluation_results = []

for model_name, scenario, model, optimized_threshold in final_models:

    y_prob = model.predict_proba(X_test)[:, 1]

    predictions = pd.DataFrame({
        "y_true": y_test.to_numpy(),
        "y_prob": y_prob,
        "y_pred_default": (y_prob >= 0.5).astype(int)
    })

    thresholds = [("Default", 0.5)]

    if optimized_threshold is not None:

        thresholds.append(
            ("Optimized", optimized_threshold)
        )

        predictions["y_pred_optimized"] = (
            y_prob >= optimized_threshold
        ).astype(int)

    else:

        predictions["y_pred_optimized"] = pd.NA

        print(
            f"\n{model_name} | {scenario}: "
            "No feasible optimized threshold."
        )

    filename = model_name.replace(" ", "_") + "_" + scenario

    predictions.to_csv(
        f"{RESULTS_DIR}/predictions/{filename}.csv",
        index=False
    )

    for threshold_type, threshold in thresholds:

        result = evaluate_model(
            y_test, y_prob, threshold
        )

        evaluation_results.append({
            "model": model_name,
            "scenario": scenario,
            "threshold_type": threshold_type,
            **result
        })


# SAVE FINAL RESULTS

evaluation_df = pd.DataFrame(evaluation_results)

evaluation_df.to_csv(
    f"{RESULTS_DIR}/final_evaluation.csv",
    index=False
)


# DISPLAY SIMPLIFIED RESULTS

print("\n========== FINAL TEST RESULTS ==========\n")

summary = evaluation_df[[
    "model",
    "scenario",
    "threshold_type",
    "threshold",
    "recall",
    "precision",
    "false_alert_rate",
    "average_precision",
    "TP",
    "FP",
    "FN"
]].copy()

summary = summary.rename(columns={
    "threshold_type": "strategy",
    "false_alert_rate": "FAR",
    "average_precision": "AP"
})

print(summary.round(4).to_string(index=False))

print(f"\nAll detailed results saved to {RESULTS_DIR}/")
