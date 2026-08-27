from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import load_and_clean_data, split_features_target


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_PATH = ROOT / "models" / "customer_churn_model.joblib"


def find_dataset():
    files = list(RAW_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No CSV dataset found in data/raw/"
        )

    return files[0]


def build_preprocessor(X):

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


def main():

    print("=" * 70)
    print("CUSTOMER CHURN — TRAINING PIPELINE")
    print("=" * 70)

    dataset = find_dataset()

    print(f"Dataset: {dataset.name}")

    df = load_and_clean_data(dataset)

    X, y = split_features_target(df)

    print(f"Rows: {len(df)}")
    print(f"Features: {X.shape[1]}")
    print(f"Churn rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    preprocessor = build_preprocessor(X)

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
    }

    results = []
    trained_models = {}

    print("\nMODEL RESULTS")
    print("-" * 70)

    for name, classifier in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(
                y_test,
                predictions
            ),
            "Precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "F1-Score": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "ROC-AUC": roc_auc_score(
                y_test,
                probabilities
            )
        }

        results.append(metrics)

        trained_models[name] = pipeline

        print(
            f"{name}: "
            f"Accuracy={metrics['Accuracy']:.3f}, "
            f"F1={metrics['F1-Score']:.3f}, "
            f"ROC-AUC={metrics['ROC-AUC']:.3f}"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="ROC-AUC",
        ascending=False
    )

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[
        best_model_name
    ]

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print("\n" + "=" * 70)
    print("FINAL MODEL")
    print("=" * 70)

    print(
        f"Selected model: {best_model_name}"
    )

    print(
        f"ROC-AUC: "
        f"{results_df.iloc[0]['ROC-AUC']:.4f}"
    )

    print(
        f"Saved to: {MODEL_PATH}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()