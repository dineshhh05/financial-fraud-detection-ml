from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


def evaluate_model(y_test, y_prob, threshold):

    # Classify transactions
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    false_negative_rate = 1 - recall

    false_alert_rate = (
        fp / (tp + fp) if tp + fp > 0 else float("nan")
    )

    average_precision = average_precision_score(y_test, y_prob)

    specificity = tn / (tn + fp)

    return {
        "threshold": threshold,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "false_negative_rate": false_negative_rate,
        "false_alert_rate": false_alert_rate,
        "average_precision": average_precision,
        "specificity": specificity
    }
