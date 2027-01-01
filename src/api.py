"""Real-time prediction: a small web service. One passenger in, one answer out."""
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from common import MODEL_FILE

app = FastAPI(title="Titanic model")
model = joblib.load(MODEL_FILE)              # load the model once, when the service starts


class Passenger(BaseModel):                  # wrong input is refused automatically
    age: float = Field(29, ge=0, le=100)
    sibsp: int = Field(0, ge=0)              # brothers, sisters, husband or wife on board
    parch: int = Field(0, ge=0)              # parents or children on board
    fare: float = Field(80, ge=0)
    pclass: Literal[1, 2, 3] = 1
    sex: Literal["male", "female"] = "female"
    embarked: Literal["S", "C", "Q"] = "S"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger):
    row = pd.DataFrame([passenger.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    return {"survived": int(probability >= 0.5), "probability": round(probability, 3)}
