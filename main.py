from src.preprocessing import preprocess_data
from src.resampling import oversample_data, undersample_data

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