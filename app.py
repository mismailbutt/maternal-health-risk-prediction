import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.joblib"))  # reload the saved Pipeline


class Readings(BaseModel):
    Age: float = Field(ge=10, le=70)
    SystolicBP: float = Field(ge=70, le=200)
    DiastolicBP: float = Field(ge=40, le=130)
    BS: float = Field(ge=3, le=25)
    BodyTemp: float = Field(ge=95, le=106)
    HeartRate: float = Field(ge=40, le=140)


@app.get("/")
def home():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))


@app.get("/results")
def results():
    with open(os.path.join(BASE_DIR, "results.json")) as f:
        return json.load(f)


@app.post("/predict")
def predict(readings: Readings):
    row = pd.DataFrame([readings.model_dump()])
    chances = model.predict_proba(row)[0]
    return {
        "risk": str(model.predict(row)[0]),
        "chances": {str(c): round(float(p) * 100) for c, p in zip(model.classes_, chances)},
    }
