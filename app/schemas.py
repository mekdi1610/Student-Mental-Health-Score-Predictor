"""
Pydantic schemas: the contract between the frontend and the model.

If a request breaks this contract, FastAPI returns HTTP 422 before the
pipeline ever runs.
"""

from typing import Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """One typed field per model input."""

    Age: int = Field(
        ...,
        ge=13,
        le=80,
        description="Age in years. The training data itself covers ages 18-24.",
        examples=[21],
    )
    Gender: Literal["Male", "Female"]
    Country: str = Field(..., min_length=1, examples=["India"])
    Academic_Level: Literal["High School", "Undergraduate", "Graduate"]
    Most_Used_Platform: Literal[
        "Facebook",
        "Instagram",
        "KakaoTalk",
        "LINE",
        "LinkedIn",
        "Snapchat",
        "TikTok",
        "Twitter",
        "VKontakte",
        "WeChat",
        "WhatsApp",
        "YouTube",
    ]
    Purpose_Of_Use: Literal["Education", "Entertainment", "Networking", "News"]
    Avg_Daily_Usage_Hours: float = Field(..., ge=0, le=24, examples=[4.5])
    Daily_Unlocks: int = Field(..., ge=0, le=500, examples=[134])
    Study_Hours: float = Field(..., ge=0, le=24, examples=[4.5])
    Physical_Activity_Hours: float = Field(..., ge=0, le=24, examples=[2.0])
    Sleep_Hours_Per_Night: float = Field(..., ge=0, le=24, examples=[7.0])
    Stress_Level: Literal["Low", "Medium", "High", "Very High"]


class PredictResponse(BaseModel):
    """What /predict sends back to the frontend."""

    predicted_mental_health_score: float = Field(
        ...,
        description="Predicted Mental_Health_Score on the original ~3 to ~10 scale.",
    )
    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "How much the Random Forest trees agree. 1.0 means every tree "
            "gave the same score; lower values mean more disagreement."
        ),
    )
    uncertainty: float = Field(
        ...,
        ge=0,
        description="Standard deviation of the individual tree predictions.",
    )
    typical_error: float = Field(
        ...,
        description="Mean absolute error of this model on the held-out test set.",
    )
    band: Literal["lower", "moderate", "higher"] = Field(
        ...,
        description="Coarse reading of the predicted score for the UI.",
    )
    note: str = Field(
        ...,
        description="Human-readable interpretation, including any extrapolation warning.",
    )


class FeatureImportance(BaseModel):
    feature: str
    importance: float


class MetaResponse(BaseModel):
    model_name: str
    task: str
    target: str
    n_rows: int
    test_r2: float
    test_mae: float
    test_rmse: float
    train_age_min: int
    train_age_max: int
    target_min: float
    target_max: float
    top_countries: list[str]
    top_features: list[FeatureImportance]
