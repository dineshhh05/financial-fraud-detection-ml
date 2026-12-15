import pandas as pd
from sklearn.metrics import precision_recall_curve


def get_threshold_curve(y_val, y_prob):

    precision, recall, thresholds = precision_recall_curve(
        y_val, y_prob
    )

    return pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],
        "recall": recall[:-1],
        "false_alert_rate": 1 - precision[:-1]
    })


def select_threshold(curve, target_recall):

    # Find thresholds meeting the recall requirement
    candidates = curve[
        curve["recall"] >= target_recall
    ]

    if candidates.empty:
        return None

    # Minimize FAR, then maximize recall
    best = candidates.sort_values(
        by=["false_alert_rate", "recall", "threshold"],
        ascending=[True, False, False]
    ).iloc[0]

    return best.to_dict()


def analyze_thresholds(curve):

    recall_targets = [0.50, 0.60, 0.70, 0.80, 0.90]

    results = []

    for target in recall_targets:

        best = select_threshold(curve, target)

        if best is not None:
            results.append({
                "target_recall": target,
                **best
            })

        else:
            results.append({
                "target_recall": target,
                "threshold": None,
                "precision": None,
                "recall": None,
                "false_alert_rate": None
            })

    return pd.DataFrame(results)
