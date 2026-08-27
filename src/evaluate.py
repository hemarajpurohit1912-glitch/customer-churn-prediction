from pathlib import Path
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sklearn.model_selection import train_test_split

from preprocessing import (
    load_and_clean_data,
    split_features_target
)


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"

MODEL_PATH = (
    ROOT
    / "models"
    / "customer_churn_model.joblib"
)


def find_dataset():

    files = list(
        RAW_DIR.glob("*.csv")
    )

    if not files:
        raise FileNotFoundError(
            "No CSV dataset found in data/raw/"
        )

    return files[0]


def main():

    print("=" * 70)
    print("CUSTOMER CHURN — MODEL EVALUATION")
    print("=" * 70)

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Model not found. Run python src/train.py first."
        )

    dataset = find_dataset()

    df = load_and_clean_data(
        dataset
    )

    X, y = split_features_target(
        df
    )

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(
        MODEL_PATH
    )

    predictions = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    print("\nMETRICS")
    print("-" * 70)

    print(
        f"Accuracy : "
        f"{accuracy_score(y_test, predictions):.4f}"
    )

    print(
        f"Precision: "
        f"{precision_score(y_test, predictions, zero_division=0):.4f}"
    )

    print(
        f"Recall   : "
        f"{recall_score(y_test, predictions, zero_division=0):.4f}"
    )

    print(
        f"F1-Score : "
        f"{f1_score(y_test, predictions, zero_division=0):.4f}"
    )

    print(
        f"ROC-AUC  : "
        f"{roc_auc_score(y_test, probabilities):.4f}"
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 70)

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "No Churn",
                "Churn"
            ],
            zero_division=0
        )
    )

    print("CONFUSION MATRIX")
    print("-" * 70)

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )


if __name__ == "__main__":
    main()