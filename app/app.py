import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

MODEL_PATH = Path("/artifacts/model.pkl")

@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield

app = FastAPI(title="Airbnb API", lifespan=lifespan)

class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: FiniteFloat | None = Field(ge=0)
    bedrooms: int | None = Field(ge=0)
    beds: int | None = Field(ge=0)
    minimum_nights: int | None = Field(ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PredictionOutput(BaseModel):
    price: float

@app.post("/predict", response_model=PredictionOutput)
def predict(listing: ListingInput):
    features = pd.DataFrame([listing.model_dump()])
    return PredictionOutput(price=float(app.state.pipeline.predict(features)[0]))

@app.get("/health")
def health():
    return {"status": "ok"}