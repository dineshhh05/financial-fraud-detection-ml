from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

# Function to oversample data
def oversample_data(X_train, y_train):

    oversampler = RandomOverSampler(
        sampling_strategy = 0.1,  # Creates one fraudulent sample for every ten legitimate samples
        random_state = 42
    )

    X_over, y_over = oversampler.fit_resample(X_train, y_train)

    return X_over, y_over

# Function to undersample the data
def undersample_data(X_train, y_train):

    undersampler = RandomUnderSampler(
        sampling_strategy=0.1,  # Maintains one fraudulent transaction for every ten legitimate transactions
        random_state=42
    )

    X_under, y_under = undersampler.fit_resample(X_train, y_train)

    return X_under, y_under

# to print resampling_results.txt for analysis purpose
if __name__ == "__main__":

    from src.preprocessing import preprocess_data

    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_data()

    X_over, y_over = oversample_data(X_train, y_train)
    X_under, y_under = undersample_data(X_train, y_train)

    scenarios = [
        ("Original", X_train, y_train),
        ("Oversampled", X_over, y_over),
        ("Undersampled", X_under, y_under)
    ]

    for name, X, y in scenarios:

        print(f"\n========== {name.upper()} ==========")

        print("\nClass distribution:")
        print(y.value_counts())

        print("\nClass distribution (%):")
        print(y.value_counts(normalize=True) * 100)

        print("\nDataset shape:", X.shape)

        print("\nFraud-to-legitimate ratio:")
        print(y.value_counts()[1] / y.value_counts()[0])
