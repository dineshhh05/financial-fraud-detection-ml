from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data
from src.logistic_regression import tune_logistic_regression
from src.threshold import tune_threshold

# Importing the decison tree model
from src.decision_tree import tune_decision_tree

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

X_under, y_under = undersample_data(X_train, y_train)


# UNDERSAMPLING DATA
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
print("\n#============ VALIDATION AND TESTING ============#\n")

print("Validation class distribution:")
print(y_val.value_counts())
print("Validation shape:", X_val.shape)

print("\nTesting class distribution:")
print(y_test.value_counts())
print("Testing shape:", X_test.shape)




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

# DECISION TREE

print("\n#============ DECISION TREE ============#\n")

print("\n#=== DECISION TREE: ORIGINAL DATA\n")
(
    dt_original_best_model,
    dt_original_best_params,
    dt_original_best_f1,
    dt_original_best_time,
    dt_original_tuning_results
) = tune_decision_tree(
    X_train,
    y_train,
    X_val,
    y_val
)

print("\n#=== DECISION TREE: OVERSAMPLED DATA\n")

(
    dt_over_best_model,
    dt_over_best_params,
    dt_over_best_f1,
    dt_over_best_time,
    dt_over_tuning_results
) = tune_decision_tree(
    X_over,
    y_over,
    X_val,
    y_val
)

print("\n#=== DECISION TREE: UNDERSAMPLED DATA\n")

(
    dt_under_best_model,
    dt_under_best_params,
    dt_under_best_f1,
    dt_under_best_time,
    dt_under_tuning_results
) = tune_decision_tree(
    X_under,
    y_under,
    X_val,
    y_val
)