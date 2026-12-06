from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)


def evaluate_model(model, X_test, y_test, threshold):

    # Predict fraud probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Classify transactions using the specified threshold
    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    false_negative_rate = 1 - recall
    false_alert_rate = 1 - precision

    average_precision = average_precision_score(y_test, y_prob)
    specificity = tn / (tn + fp)

    # Display evaluation results
    print("\nClassification threshold:", threshold)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nTrue Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    print("\nAccuracy:", round(accuracy, 6))
    print("Recall:", round(recall, 6))
    print("Precision:", round(precision, 6))
    print("F1 Score:", round(f1, 6))
    print("False Negative Rate:", round(false_negative_rate, 6))
    print("False Alert Rate:", round(false_alert_rate, 6))
    print("Average Precision:", round(average_precision, 6))
    print("Specificity:", round(specificity, 6))

    if tp + fp == 0:
        print("\nNote: No fraud alerts were generated.")
        print("Precision is set to 0 by convention.")
        print("The actual false alert rate is undefined.")

    # Return results for comparison tables and visualizations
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