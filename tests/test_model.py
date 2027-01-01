"""Tests for the MODEL and the web service. They run after the training."""
import joblib
import pandas as pd
from fastapi.testclient import TestClient

from api import app
from common import MODEL_FILE

client = TestClient(app)
WOMAN = {"age": 29, "sibsp": 0, "parch": 0, "fare": 80, "pclass": 1, "sex": "female",
         "embarked": "S"}
MAN = {**WOMAN, "sex": "male", "pclass": 3, "fare": 8}


def test_model_learned_something_sensible():
    model = joblib.load(MODEL_FILE)
    woman, man = model.predict_proba(pd.DataFrame([WOMAN, MAN]))[:, 1]
    assert woman > man                       # rich women survived more often than poor men


def test_service_is_healthy():
    assert client.get("/health").json() == {"status": "ok"}


def test_service_gives_an_answer():
    answer = client.post("/predict", json=WOMAN)
    assert answer.status_code == 200
    assert answer.json()["survived"] == 1


def test_service_refuses_wrong_input():
    answer = client.post("/predict", json={**WOMAN, "age": -5})
    assert answer.status_code == 422         # 422 = the input is not valid
