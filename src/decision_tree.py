from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
import time

def train_decision_tree(X_train, y_train, max_depth, min_samples_leaf):

    model = DecisionTreeClassifier(
        criterion = "gini",
        max_depth = max_depth,
        min_samples_leaf = min_samples_leaf,
        min_samples_split = 2,
        random_state = 42,
        class_weight = None
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    return model, training_time


def tune_decision_tree(X_train, y_train, X_val, y_val):

    depths = [5, 10, 15, 20]
    leaf_sizes = [1, 5, 20]

    best_model = None
    best_f1 = -1
    best_params = None
    best_training_time = 0

    results = []

    # Iterate through hyperparameter combinations
    for depth in depths:
        for leaf_size in leaf_sizes:

            # Train the candidate model
            model, training_time = train_decision_tree(
                X_train,
                y_train,
                depth,
                leaf_size
            )

            # Predict using the default threshold of 0.5
            y_prob = model.predict_proba(X_val)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            # Calculate validation F1-score
            val_f1 = f1_score(y_val, y_pred, zero_division=0)

            # Store experimental results
            results.append({
                "max_depth": depth,
                "min_samples_leaf": leaf_size,
                "validation_f1": val_f1,
                "training_time": training_time
            })

            print(
                f"Depth: {depth} | "
                f"Leaf size: {leaf_size} | "
                f"Validation F1: {val_f1:.6f} | "
                f"Training time: {training_time:.2f}s"
            )

            # Retain the best-performing model
            if val_f1 > best_f1:

                best_f1 = val_f1
                best_model = model

                best_params = {
                    "max_depth": depth,
                    "min_samples_leaf": leaf_size
                }

                best_training_time = training_time

    # Display the best configuration
    print("\nBest hyperparameters:", best_params)
    print("Best validation F1:", best_f1)
    print("Best model training time:", best_training_time)

    return best_model, best_params, best_f1, best_training_time, results