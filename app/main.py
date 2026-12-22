"""
FastAPI service layer.

Loads the saved pipeline once at startup, exposes /health, /meta, and /predict,
and serves the frontend from the same origin so CORS is unnecessary.
"""

from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import MetaResponse, PredictRequest, PredictResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model.pkl"
STATIC_DIR = BASE_DIR / "static"


def group_country(country: str, top_countries: list[str]) -> str:
    """Same grouping rule used during training."""
    return country if country in top_countries else "Other"


def score_band(score: float) -> str:
    if score < 5.5:
        return "lower"
    if score < 7.0:
        return "moderate"
    return "higher"


def interpretation(score: float, age: int, train_age_min: int, train_age_max: int) -> str:
    band = score_band(score)
    reading = {
        "lower": "The predicted score sits toward the lower end of the dataset scale.",
        "moderate": "The predicted score sits near the middle of the dataset scale.",
        "higher": "The predicted score sits toward the higher end of the dataset scale.",
    }[band]

    if age < train_age_min or age > train_age_max:
        reading += (
            f" Age {age} is outside the training range of "
            f"{train_age_min}-{train_age_max}, so treat this as extrapolation."
        )
    return reading


def forest_uncertainty(pipeline, features: pd.DataFrame) -> tuple[float, float, float]:
    """
    Ask every tree in the Random Forest for a score.

    The forest prediction is the average of those tree scores.
    The standard deviation of the tree scores is the uncertainty:
    if the trees disagree a lot, the average is less stable.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    forest = pipeline.named_steps["random forest"]
    transformed = preprocessor.transform(features)

    tree_scores = np.array(
        [tree.predict(transformed)[0] for tree in forest.estimators_],
        dtype=float,
    )
    prediction = float(tree_scores.mean())
    uncertainty = float(tree_scores.std())
    confidence = float(1.0 / (1.0 + uncertainty))
    return prediction, confidence, uncertainty


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model.pkl once when the server starts, not on every request."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH} is missing. Run `python train.py` first."
        )

    artifact = joblib.load(MODEL_PATH)
    app.state.artifact = artifact
    app.state.pipeline = artifact["pipeline"]
    print(f"Loaded model from {MODEL_PATH}")
    yield
    app.state.pipeline = None
    app.state.artifact = None


app = FastAPI(
    title="Student Mental Health Score Predictor",
    description=(
        "Predicts a student's Mental Health Score from social-media and "
        "lifestyle inputs. Frontend and API share this origin, so CORS "
        "headers are not required."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Uptime check used by Render and by local smoke tests."""
    model_loaded = getattr(app.state, "pipeline", None) is not None
    return {
        "status": "ok" if model_loaded else "degraded",
        "model_loaded": model_loaded,
    }


@app.get("/meta", response_model=MetaResponse)
def meta():
    """Model card data for the frontend and for anyone inspecting the API."""
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return MetaResponse(
        model_name=artifact.get("model_name", "RandomForestRegressor"),
        task="regression",
        target="Mental_Health_Score",
        n_rows=int(artifact.get("n_rows", 0)),
        test_r2=round(float(artifact["test_r2"]), 3),
        test_mae=round(float(artifact["test_mae"]), 3),
        test_rmse=round(float(artifact.get("test_rmse", 0.0)), 3),
        train_age_min=int(artifact.get("train_age_min", 18)),
        train_age_max=int(artifact.get("train_age_max", 24)),
        target_min=round(float(artifact["target_min"]), 2),
        target_max=round(float(artifact["target_max"]), 2),
        top_countries=list(artifact["top_countries"]),
        top_features=artifact.get("top_features", []),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    """
    Validate the JSON body with Pydantic, then run the saved pipeline.

    FastAPI + Pydantic already rejected bad types and out-of-range values
    before this function is called.
    """
    pipeline = getattr(app.state, "pipeline", None)
    artifact = getattr(app.state, "artifact", None)
    if pipeline is None or artifact is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    row = payload.model_dump()
    row["Grouped_country"] = group_country(row["Country"], artifact["top_countries"])
    features = pd.DataFrame([row])[artifact["feature_cols"]]

    prediction, confidence, uncertainty = forest_uncertainty(pipeline, features)
    train_age_min = int(artifact.get("train_age_min", 18))
    train_age_max = int(artifact.get("train_age_max", 24))

    return PredictResponse(
        predicted_mental_health_score=round(prediction, 2),
        confidence=round(confidence, 3),
        uncertainty=round(uncertainty, 3),
        typical_error=round(float(artifact["test_mae"]), 3),
        band=score_band(prediction),
        note=interpretation(prediction, payload.Age, train_age_min, train_age_max),
    )


@app.get("/")
def serve_frontend():
    """Serve the HTML page from the same FastAPI app as the API."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico")
def favicon():
    icon = STATIC_DIR / "favicon.svg"
    return FileResponse(icon, media_type="image/svg+xml")


# CSS and JS live under /static. Mounted after the API routes so /predict
# and /health keep working.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
