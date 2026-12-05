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