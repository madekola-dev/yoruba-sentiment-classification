import sys
from pathlib import Path

import joblib

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator


# Resolve project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"

# Make custom modules importable
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from predictor import SentimentPredictor


# Load the trained model and initialize predictor
model = joblib.load(MODEL_PATH)
predictor = SentimentPredictor(model)


# Initialize FastAPI
app = FastAPI(
    title="Yoruba Sentiment Classification API",
    description=(
        "An API for classifying Yoruba social media text "
        "into positive, negative, and neutral sentiment."
    ),
    version="1.0.0"
)


# Define the prediction request structure
class PredictionRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        description="Yoruba text to classify"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty or whitespace only.")
        return value


# Root endpoint
@app.get("/")
def root():
    return {
        "message": "Yoruba Sentiment Classification API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": ["/", "/health", "/predict"]
    }


# Health-check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Sentiment prediction endpoint
@app.post("/predict")
def predict_sentiment(request: PredictionRequest):
    prediction = predictor.predict(request.text)

    return {
        "text": request.text,
        "sentiment": prediction
    }
