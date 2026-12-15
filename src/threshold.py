import numpy as np
from sklearn.metrics import precision_recall_curve


def tune_threshold(y_val, y_prob, max_far=0.10):

    # Calculate precision and recall at all available thresholds
    precision, recall, thresholds = precision_recall_curve(
        y_val, y_prob
    )

    # Remove the final point without a corresponding threshold
    precision = precision[:-1]
    recall = recall[:-1]

    # Calculate false alert rate
    far = 1 - precision

    # Find thresholds satisfying the FAR constraint
    valid_indices = np.where(
        (far <= max_far + 1e-12) & (recall > 0)
    )[0]

    # No threshold satisfies the constraint
    if len(valid_indices) == 0:
        return None, None, None

    # Maximize recall
    best_recall = np.max(recall[valid_indices])

    candidates = valid_indices[
        recall[valid_indices] == best_recall
    ]

    # Break ties by minimizing FAR
    best_index = candidates[np.argmin(far[candidates])]

    return (
        thresholds[best_index],
        recall[best_index],
        far[best_index]
    )
