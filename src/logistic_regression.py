from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

# MODEL TRAINING
def train_logistic_regression(X_train, y_train, C=1.0):

    # Scale numerical features
    scaler = ColumnTransformer(
        transformers=[
            ("scaling", StandardScaler(), ["step", "amount"])
        ],
        remainder="passthrough"
    )

    # Initialize Logistic Regression
    model = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=1000
    )

    # Combine scaling and model training
    pipeline = Pipeline([
        ("scaler", scaler),
        ("model", model)
    ])

    # Train the model
    pipeline.fit(X_train, y_train)

    return pipeline



# HYPERPARAMETER TUNING
def tune_logistic_regression(X_train, y_train, X_val, y_val):

    C_values = [0.01, 0.1, 1.0, 10.0]
    best_score = -1
    best_model = None
    best_C = None

    for C in C_values:
        # Train model using the current C value
        model = train_logistic_regression(X_train, y_train, C)

        # Predict fraud probabilities on validation data
        y_val_prob = model.predict_proba(X_val)[:, 1]

        # Calculate validation average precision
        score = average_precision_score(y_val, y_val_prob)

        print(f"C = {C}, Validation AP = {score:.6f}")

        # Store the best-performing model
        if score > best_score:
            best_score = score
            best_model = model
            best_C = C

    print("\nBest C:", best_C)
    print("Best validation AP:", best_score)

    return best_model, best_C, best_score
