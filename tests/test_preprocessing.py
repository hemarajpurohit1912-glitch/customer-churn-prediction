import pandas as pd
from src.preprocessing import clean_data


def test_total_charges_is_numeric():
    df = pd.DataFrame({
        "TotalCharges": ["100.5", "200", "invalid"],
        "Churn": ["Yes", "No", "Yes"],
    })

    cleaned = clean_data(df)

    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])


def test_churn_is_binary():
    df = pd.DataFrame({
        "TotalCharges": ["100", "200"],
        "Churn": ["Yes", "No"],
    })

    cleaned = clean_data(df)

    assert set(cleaned["Churn"].dropna().unique()) <= {0, 1}
