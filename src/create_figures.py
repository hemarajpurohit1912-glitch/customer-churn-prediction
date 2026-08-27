from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_curve,
    auc,
)

from sklearn.model_selection import train_test_split

from preprocessing import (
    load_and_clean_data,
    split_features_target,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "customer_churn_model.joblib"
FIGURES_DIR = ROOT / "reports" / "figures"


def find_dataset():
    files = list(DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No CSV dataset found in data/raw/"
        )

    return files[0]


def main():

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = find_dataset()

    df = load_and_clean_data(dataset)

    X, y = split_features_target(df)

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

    # --------------------------------------------------
    # 1. CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        predictions
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Churn",
            "Churn"
        ]
    )

    display.plot(
        ax=ax,
        values_format="d"
    )

    ax.set_title(
        "Customer Churn — Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # 2. ROC CURVE
    # --------------------------------------------------

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    roc_auc = auc(
        fpr,
        tpr
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC = {roc_auc:.3f})"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set_xlabel(
        "False Positive Rate"
    )

    ax.set_ylabel(
        "True Positive Rate"
    )

    ax.set_title(
        "Customer Churn — ROC Curve"
    )

    ax.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # 3. MODEL COMPARISON
    # --------------------------------------------------

    models = [
        "Logistic Regression",
        "Random Forest"
    ]

    roc_scores = [
        0.8359,
        0.8320
    ]

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    bars = ax.bar(
        models,
        roc_scores
    )

    ax.set_ylim(
        0.75,
        0.90
    )

    ax.set_ylabel(
        "ROC-AUC"
    )

    ax.set_title(
        "Model Comparison — ROC-AUC"
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("=" * 60)
    print("FIGURES CREATED SUCCESSFULLY")
    print("=" * 60)

    print(
        f"Saved to: {FIGURES_DIR}"
    )

    print()
    print("Created:")
    print("1. confusion_matrix.png")
    print("2. roc_curve.png")
    print("3. model_comparison.png")


if __name__ == "__main__":
    main()