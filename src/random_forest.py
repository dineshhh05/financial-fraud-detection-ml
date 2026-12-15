
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
import time


def train_random_forest(
    X_train, y_train, n_estimators, max_depth, min_samples_leaf
):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        class_weight=None,
        n_jobs=-1
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    return model, training_time


def tune_random_forest(X_train, y_train, X_val, y_val):

    estimators = [50, 100]
    depths = [10, 20]
    leaf_sizes = [5, 20]

    best_model = None
    best_ap = -1
    best_params = None
    best_training_time = 0

    results = []

    # Iterate through hyperparameter combinations
    for n in estimators:
        for depth in depths:
            for leaf_size in leaf_sizes:

                # Train the candidate model
                model, training_time = train_random_forest(
                    X_train,
                    y_train,
                    n,
                    depth,
                    leaf_size
                )

                # Predict fraud probabilities
                y_prob = model.predict_proba(X_val)[:, 1]

                # Calculate validation Average Precision
                val_ap = average_precision_score(y_val, y_prob)

                # Calculate F1 at the default threshold
                y_pred = (y_prob >= 0.5).astype(int)
                val_f1 = f1_score(
                    y_val, y_pred, zero_division=0
                )

                # Store experimental results
                results.append({
                    "n_estimators": n,
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size,
                    "validation_ap": val_ap,
                    "validation_f1": val_f1,
                    "training_time": training_time
                })

                print(
                    f"Trees: {n} | "
                    f"Depth: {depth} | "
                    f"Leaf size: {leaf_size} | "
                    f"Validation AP: {val_ap:.6f} | "
                    f"Validation F1: {val_f1:.6f} | "
                    f"Training time: {training_time:.2f}s",
                    flush=True
                )

                # Retain the model with the highest AP
                if val_ap > best_ap:

                    best_ap = val_ap
                    best_model = model

                    best_params = {
                        "n_estimators": n,
                        "max_depth": depth,
                        "min_samples_leaf": leaf_size
                    }

                    best_training_time = training_time

    # Display the best configuration
    print("\nBest hyperparameters:", best_params)
    print("Best validation AP:", best_ap)
    print("Best model training time:", best_training_time)

    return (
        best_model,
        best_params,
        best_ap,
        best_training_time,
        results
    )
