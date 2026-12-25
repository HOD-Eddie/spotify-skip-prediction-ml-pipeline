from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "spotify_skip_model.joblib"

FEATURES = ["platform", "reason_start", "shuffle"]


# load the model at this point
if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# creating an api instance
app = FastAPI(
    title="Spotify Skip Prediction API",
    description="Predicts whether a Spotify listening event will be skipped.",
    version="1.0.0",
)


# i'm defining my response bodies, or request and response schemas, to have a preset of how data is presented to my endpoint
class PredictionRequest(BaseModel):
    platform: str = Field(min_length=1)
    reason_start: str = Field(min_length=1)
    shuffle: bool


class PredictionResponse(BaseModel):
    prediction: bool
    result: str
    skip_probability: float


# making a prediction service, so to simplify how much of code goes into my /predict endpoint
def make_prediction(request: PredictionRequest) -> PredictionResponse:

    input_data = pd.DataFrame(
        [
            {
                "platform": request.platform,
                "reason_start": request.reason_start,
                "shuffle": request.shuffle,
            }
        ],
        columns=FEATURES,
    )

    prediction = bool(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]
    true_class_index = list(model.classes_).index(True)

    skip_probability = float(probabilities[true_class_index])

    return PredictionResponse(
        prediction=prediction,
        result="Skipped" if prediction else "Not skipped",
        skip_probability=round(skip_probability, 4),
    )


# define my enpoints
@app.get("/")
def home():
    return {
        "message": "Spotify Skip Prediction API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": (hasattr(model, "predict") and hasattr(model, "predict_proba")),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    return make_prediction(request)
