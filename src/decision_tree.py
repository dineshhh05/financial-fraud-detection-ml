from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score
from itertools import product
import time


def tune_decision_tree(X_train, y_train, X_val, y_val):

    depths = [5, 10, 15, 20]
    leaf_sizes = [1, 5, 20]

    best_model = None
    best_result = None
    best_ap = -1

    results = []

    for depth, leaf_size in product(depths, leaf_sizes):

        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            min_samples_leaf=leaf_size,
            random_state=42
        )

        # Train the model
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start_time

        # Evaluate validation Average Precision
        y_prob = model.predict_proba(X_val)[:, 1]
        val_ap = average_precision_score(y_val, y_prob)

        result = {
            "max_depth": depth,
            "min_samples_leaf": leaf_size,
            "validation_ap": val_ap,
            "training_time": training_time
        }

        results.append(result)

        # Select the model with the highest validation AP
        if val_ap > best_ap:
            best_ap = val_ap
            best_model = model
            best_result = result

    return best_model, best_result, results
