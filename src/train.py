from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/spotify_history.csv"
CATEGORICAL_FEATURES = ["platform", "reason_start", "shuffle"]

FEATURES = CATEGORICAL_FEATURES


def load_data(path: str) -> pd.DataFrame:
    """Load Spotify listening history."""
    df = pd.read_csv(path)

    df["ts"] = pd.to_datetime(
        df["ts"],
        errors="coerce",
        utc=True,
    )

    return df


def prepare_data(df: pd.DataFrame):
    """Prepare features and target without post-playback information."""

    df = df.dropna(subset=["ts", "skipped"]).copy()

    df = df[df["ts"].dt.year.isin([2023, 2024])].copy()

    X = df[FEATURES].copy()
    y = df["skipped"].astype(bool).copy()

    return X, y, df["ts"]


def build_pipeline():
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    model = Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=42
                ),
            ),
        ]
    )

    return model


def evaluate_model(model, X, y, name):
    """Evaluate a trained model."""

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    print(f"\n--- {name} ---")

    print("Accuracy:", round(accuracy_score(y, predictions), 4))

    print(
        "ROC-AUC:",
        round(roc_auc_score(y, probabilities), 4),
    )

    print(
        "PR-AUC (Average Precision):",
        round(average_precision_score(y, probabilities), 4),
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y,
            predictions,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions))


def main():
    df = load_data(DATA_PATH)
    X, y, timestamps = prepare_data(df)

    train_mask = (timestamps.dt.year == 2023) & (timestamps.dt.month <= 9)

    validation_mask = (timestamps.dt.year == 2023) & (timestamps.dt.month >= 10)

    test_mask = timestamps.dt.year == 2024

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[validation_mask], y[validation_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    # Phase 1: Train using January–September 2023.
    model = build_pipeline()

    print("--- INITIAL TRAINING ---")
    model.fit(X_train, y_train)

    # Phase 2: Evaluate using October–December 2023.
    evaluate_model(model, X_val, y_val, "VALIDATION RESULTS")

    # Phase 3: Retrain using all of 2023.
    X_2023 = X[timestamps.dt.year == 2023]
    y_2023 = y[timestamps.dt.year == 2023]

    final_model = build_pipeline()

    print("\n--- FINAL TRAINING ---")
    final_model.fit(X_2023, y_2023)

    # Phase 4: Evaluate once on the untouched 2024 test set.
    evaluate_model(final_model, X_test, y_test, "FINAL TEST RESULTS")

    # Phase 5: Save the complete pipeline.
    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        final_model,
        "models/spotify_skip_model.joblib",
    )

    print("\nModel saved successfully!")
    print("Location: models/spotify_skip_model.joblib")


if __name__ == "__main__":
    main()
