"""Batch prediction: read a file with many passengers, write a file with all answers."""
import os
import sys

import joblib
import pandas as pd

from common import FEATURES, MODEL_FILE

input_file = sys.argv[1] if len(sys.argv) > 1 else "data/new_normal.csv"
model = joblib.load(MODEL_FILE)
passengers = pd.read_csv(input_file)

passengers["prediction"] = model.predict(passengers[FEATURES])
passengers["probability"] = model.predict_proba(passengers[FEATURES])[:, 1].round(3)

os.makedirs("predictions", exist_ok=True)
passengers.to_csv("predictions/predictions.csv", index=False)
print(passengers[["sex", "age", "pclass", "prediction", "probability"]].head())
print(f"{len(passengers)} passengers -> predictions/predictions.csv")
print(f"predicted survivors: {passengers['prediction'].mean():.1%}")
