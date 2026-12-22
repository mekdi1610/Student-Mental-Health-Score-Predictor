"""
Train the student mental-health pipeline and save it as model.pkl.

This script repeats the modeling steps from ML_Project.ipynb:
  1. Load the CSV
  2. Clean impossible values
  3. Group rare countries into "Other"
  4. Fit a Random Forest pipeline (preprocessing + model together)
  5. Save the whole pipeline so the API can call .predict() on raw rows
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Student Social Media And Mental Health Impact.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

SKEWED_COL = ["Study_Hours"]
OTHER_NUMERIC_COLS = [
    "Age",
    "Avg_Daily_Usage_Hours",
    "Daily_Unlocks",
    "Physical_Activity_Hours",
    "Sleep_Hours_Per_Night",
]
ORDINAL_COL = ["Stress_Level"]
NOMINAL_COL = [
    "Gender",
    "Academic_Level",
    "Most_Used_Platform",
    "Purpose_Of_Use",
    "Grouped_country",
]
FEATURE_COLS = SKEWED_COL + OTHER_NUMERIC_COLS + ORDINAL_COL + NOMINAL_COL


def group_countries(country: str, top_countries: list[str]) -> str:
    """Keep the 10 most common countries; bucket every other country as Other."""
    return country if country in top_countries else "Other"


def build_preprocessor() -> ColumnTransformer:
    skew_pipeline = Pipeline(
        steps=[
            ("log_transform", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    plain_numeric_pipeline = Pipeline(steps=[("scale", StandardScaler())])
    ordinal_pipeline = Pipeline(
        steps=[
            (
                "encode",
                OrdinalEncoder(categories=[["Low", "Medium", "High", "Very High"]]),
            )
        ]
    )
    nominal_pipeline = Pipeline(
        steps=[("encode", OneHotEncoder(handle_unknown="ignore"))]
    )

    return ColumnTransformer(
        transformers=[
            ("Skewed_Pipeline", skew_pipeline, SKEWED_COL),
            ("Plain_Numeric", plain_numeric_pipeline, OTHER_NUMERIC_COLS),
            ("Ordinal", ordinal_pipeline, ORDINAL_COL),
            ("Normal", nominal_pipeline, NOMINAL_COL),
        ]
    )


def top_feature_importances(pipeline: Pipeline, limit: int = 8) -> list[dict]:
    preprocessor = pipeline.named_steps["preprocessor"]
    forest = pipeline.named_steps["random forest"]
    names = preprocessor.get_feature_names_out()
    ranked = sorted(
        zip(names, forest.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    return [
        {"feature": str(name), "importance": round(float(score), 4)}
        for name, score in ranked[:limit]
    ]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    df["Physical_Activity_Hours"] = df["Physical_Activity_Hours"].clip(lower=0)

    top_countries = df["Country"].value_counts().index[:10].tolist()
    df["Grouped_country"] = df["Country"].apply(
        lambda country: group_countries(country, top_countries)
    )

    X = df[FEATURE_COLS]
    y = df["Mental_Health_Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("random forest", RandomForestRegressor(random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    test_r2 = float(r2_score(y_test, preds))
    test_mae = float(mean_absolute_error(y_test, preds))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    print(f"Test R2  : {test_r2:.4f}")
    print(f"Test MAE : {test_mae:.4f}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Top countries kept as-is: {top_countries}")

    artifact = {
        "pipeline": pipeline,
        "top_countries": top_countries,
        "feature_cols": FEATURE_COLS,
        "target_min": float(y.min()),
        "target_max": float(y.max()),
        "train_age_min": int(df["Age"].min()),
        "train_age_max": int(df["Age"].max()),
        "n_rows": int(len(df)),
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "top_features": top_feature_importances(pipeline),
        "model_name": "RandomForestRegressor",
        "sklearn_pipeline": True,
    }
    joblib.dump(artifact, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved pipeline to {MODEL_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
