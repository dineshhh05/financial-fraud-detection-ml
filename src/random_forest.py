
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from src.threshold import tune_threshold
from itertools import product
import time


def tune_random_forest(X_train, y_train, X_val, y_val, max_far=0.10):

    depths = [10, 20, None]
    leaf_sizes = [5, 20]
    fraud_weights = [1, 5]

    best_model = None
    best_result = None
    best_key = None

    results = []

    for depth, leaf_size, weight in product(
        depths, leaf_sizes, fraud_weights
    ):

        params = {
            "n_estimators": 100,
            "max_depth": depth,
            "min_samples_leaf": leaf_size,
            "class_weight": {0: 1, 1: weight}
        }

        model = RandomForestClassifier(
            **params,
            criterion="gini",
            max_features="sqrt",
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )

        # Train model
        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start_time

        # Validation probabilities
        y_prob = model.predict_proba(X_val)[:, 1]

        val_ap = average_precision_score(y_val, y_prob)

        # FAR-constrained threshold optimization
        threshold, recall, far = tune_threshold(
            y_val, y_prob, max_far=max_far
        )

        result = {
            **params,
            "threshold": threshold,
            "validation_recall": recall,
            "validation_far": far,
            "validation_ap": val_ap,
            "training_time": training_time
        }

        results.append(result)

        # Select candidates by recall, FAR, then AP
        if threshold is not None:

            key = (1, recall, -far, val_ap)

            print(
                f"Depth: {depth} | "
                f"Leaf: {leaf_size} | "
                f"Fraud weight: {weight} | "
                f"Threshold: {threshold:.6f} | "
                f"Recall: {recall:.4f} | "
                f"FAR: {far:.4f} | "
                f"AP: {val_ap:.4f} | "
                f"Time: {training_time:.2f}s",
                flush=True
            )

        else:

            # AP-based fallback for baseline evaluation only
            key = (0, 0, 0, val_ap)

            print(
                f"Depth: {depth} | "
                f"Leaf: {leaf_size} | "
                f"Fraud weight: {weight} | "
                f"No feasible threshold | "
                f"AP: {val_ap:.4f}",
                flush=True
            )

        if best_key is None or key > best_key:

            best_key = key
            best_model = model
            best_result = result

    print("\nBest Random Forest configuration:")

    for key, value in best_result.items():
        print(f"{key}: {value}")

    return best_model, best_result, results
