import numpy as np
from sklearn.metrics import precision_recall_curve


def tune_threshold(model, X_val, y_val):

    # Predict fraud probabilities
    y_val_prob = model.predict_proba(X_val)[:, 1]

    # Calculate precision and recall at different thresholds
    precision, recall, thresholds = precision_recall_curve(
        y_val, y_val_prob
    )

    # Calculate F1 scores for each threshold
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    # Find the threshold with the highest F1 score
    best_index = np.argmax(f1_scores)

    best_threshold = thresholds[best_index]
    best_f1 = f1_scores[best_index]

    print("\nBest threshold:", best_threshold)
    print("Best validation F1 score:", best_f1)

    return best_threshold, best_f1


def tune_threshold_by_far(model, X_val, y_val, max_far=0.20):

    # Predict fraud probabilities
    y_val_prob = model.predict_proba(X_val)[:, 1]

    # Calculate precision and recall at different thresholds
    precision, recall, thresholds = precision_recall_curve(
        y_val, y_val_prob
    )

    # Remove the final point, which has no corresponding threshold
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate false alert rates
    far = 1 - precision

    # Find thresholds that satisfy the FAR limit
    valid_indices = np.where(
        (far <= max_far) & (recall > 0)
    )[0]

    # Check if any threshold satisfies the requirement
    if len(valid_indices) == 0:
        print(f"\nNo valid threshold for FAR <= {max_far:.0%}")
        return None, None, None

    # Select the highest recall
    best_recall = np.max(recall[valid_indices])

    # Find thresholds tied for highest recall
    candidates = valid_indices[
        recall[valid_indices] == best_recall
    ]

    # Break ties by selecting the lowest FAR
    best_index = candidates[np.argmin(far[candidates])]

    best_threshold = thresholds[best_index]
    best_far = far[best_index]

    print("\nMaximum allowed FAR:", max_far)
    print("Best threshold:", best_threshold)
    print("Validation recall:", best_recall)
    print("Validation precision:", precision[best_index])
    print("Validation FAR:", best_far)

    return best_threshold, best_recall, best_far
