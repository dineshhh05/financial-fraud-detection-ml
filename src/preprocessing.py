import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import builtins

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)


def preprocess_data(verbose=False, nrows=1_048_575):

    print = builtins.print if verbose else lambda *args, **kwargs: None

    # Load the original dataset
    df = pd.read_csv("data/paysim_dataset.csv", nrows=nrows)

    print("Original dataset shape:")
    print(df.shape)

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nTotal missing values:")
    print(df.isnull().sum().sum())


    #DROPPING UNSUITABLE FEATURES
    print ("\n\n#============ AFTER DROPPING ============#\n")
    
    # Remove unsuitable features and potential data leakage
    df = df.drop(columns=[
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
        "nameOrig",
        "nameDest",
        "isFlaggedFraud"
    ])

    print("Remaining columns:")
    print(df.columns.tolist())

    print("\nDataset shape after removing columns:")
    print(df.shape)

    # Feature engineering
    df["hour_of_day"] = df["step"] % 24


    # Separate input features and target variable
    X = df.drop(columns=["isFraud"])
    y = df["isFraud"]

    print("\nInput features:")
    print(X.columns.tolist())

    print("\nTarget variable:")
    print(y.name)

    print("\nShape of X:", X.shape)
    print("Shape of y:", y.shape)



    #SPLITTING
    print ("\n\n#============ AFTER SPLITTING ============#\n")

    # Split into 60% training and 40% temporary data
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.4,
        random_state=42,
        stratify=y
    )

    # Split 40% temporary data into 20% validation and 20% testing sets
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    print("Training set shape:", X_train.shape)
    print("Validation set shape:", X_val.shape)
    print("Testing set shape:", X_test.shape)


    # Verification of class distribution
    print("\nTraining class distribution (%):")
    print(y_train.value_counts(normalize=True) * 100)

    print("\nValidation class distribution (%):")
    print(y_val.value_counts(normalize=True) * 100)

    print("\nTesting class distribution (%):")
    print(y_test.value_counts(normalize=True) * 100)



    # ENCODING CATEGORY
    print ("\n\n#============ AFTER ENCODING ============#\n")

    # Initialize one-hot encoder
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype="int8"
    )

    # Fit the encoder on training data only
    encoder.fit(X_train[["type"]])

    # Function to encode categorical features
    def encode_type(data):
        encoded = encoder.transform(data[["type"]])

        encoded_df = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(["type"]),
            index=data.index
        )

        data = data.drop(columns=["type"])
        return pd.concat([data, encoded_df], axis=1)

    # Transform training, validation and testing sets
    X_train = encode_type(X_train)
    X_val = encode_type(X_val)
    X_test = encode_type(X_test)

    print("\nEncoded feature names:")
    print(X_train.columns.tolist())

    print("\nFirst five encoded records:")
    print(X_train.head())

    print("\nTraining set shape:", X_train.shape)
    print("Validation set shape:", X_val.shape)
    print("Testing set shape:", X_test.shape)



    # CHECK FOR MISSING VALUES AFTER PREPROCESSING
    print ("\n\n#============ AFTER PREPROCESSING ============#\n")

    print("Missing values after preprocessing:")

    print("Training:", X_train.isnull().sum().sum())
    print("Validation:", X_val.isnull().sum().sum())
    print("Testing:", X_test.isnull().sum().sum())

    # Verify the final dimensions
    print("\nFinal dataset dimensions:")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)


    # Verify data types
    print("\nFinal feature data types:")
    print(X_train.dtypes)


    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    preprocess_data(verbose=True)

