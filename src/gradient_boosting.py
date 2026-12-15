from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from src.threshold import tune_threshold
from itertools import product
import time


def tune_gradient_boosting(
    X_train, y_train, X_val, y_val, max_far=0.10
):

    leaf_nodes = [15, 31]
    leaf_sizes = [5, 20]
    fraud_weights = [1, 5]

    best_model = None
    best_result = None
    best_key = None

    results = []

    for nodes, leaf_size, weight in product(
        leaf_nodes, leaf_sizes, fraud_weights
    ):

        params = {
            "max_iter": 150,
            "learning_rate": 0.1,
            "max_leaf_nodes": nodes,
            "min_samples_leaf": leaf_size,
            "class_weight": {0: 1, 1: weight}
        }

        model = HistGradientBoostingClassifier(
            **params,
            early_stopping=False,
            random_state=42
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
                f"Leaf nodes: {nodes} | "
                f"Leaf size: {leaf_size} | "
                f"Fraud weight: {weight} | "
                f"Threshold: {threshold:.6f} | "
                f"Recall: {recall:.4f} | "
                f"FAR: {far:.4f} | "
                f"AP: {val_ap:.4f} | "
                f"Time: {training_time:.2f}s",
                flush=True
            )

        else:

            # Fallback for default-threshold evaluation
            key = (0, 0, 0, val_ap)

            print(
                f"Leaf nodes: {nodes} | "
                f"Leaf size: {leaf_size} | "
                f"Fraud weight: {weight} | "
                f"No feasible threshold | "
                f"AP: {val_ap:.4f}",
                flush=True
            )

        if best_key is None or key > best_key:

            best_key = key
            best_model = model
            best_result = result

    print("\nBest Gradient Boosting configuration:")

    for key, value in best_result.items():
        print(f"{key}: {value}")

    return best_model, best_result, results
