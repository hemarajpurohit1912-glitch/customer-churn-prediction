import pandas as pd


def clean_data(data):
    """
    Clean customer churn data.

    Accepts either:
    - a pandas DataFrame
    - a CSV file path
    """

    # If a DataFrame is supplied, work directly with it.
    if isinstance(data, pd.DataFrame):
        df = data.copy()

    # Otherwise treat the input as a CSV path.
    else:
        df = pd.read_csv(data)

    # Remove duplicate records.
    df = df.drop_duplicates().copy()

    # Customer ID is an identifier, not a predictive feature.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges to numeric.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

        # Remove rows where TotalCharges could not be converted.
        df = df.dropna(
            subset=["TotalCharges"]
        )

    # Convert Churn to binary when the column exists.
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].map({
            "Yes": 1,
            "No": 0
        })

    return df.reset_index(drop=True)


def load_and_clean_data(data_path):
    """
    Load and clean a CSV dataset.
    """

    return clean_data(data_path)


def split_features_target(df):
    """
    Separate features from the target variable.
    """

    model_df = df.copy()

    if "Churn" not in model_df.columns:
        raise ValueError(
            "Target column 'Churn' was not found."
        )

    # If Churn is still text, convert it.
    if model_df["Churn"].dtype == "object":
        model_df["Churn"] = model_df["Churn"].map({
            "Yes": 1,
            "No": 0
        })

    if model_df["Churn"].isna().any():
        raise ValueError(
            "Unexpected or missing values found in Churn."
        )

    X = model_df.drop(
        columns=["Churn"]
    )

    y = model_df["Churn"].astype(int)

    return X, y