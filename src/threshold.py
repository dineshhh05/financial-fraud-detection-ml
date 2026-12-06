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