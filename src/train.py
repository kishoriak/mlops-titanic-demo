"""Train the RandomForest and save the model and its metrics."""
import json
import os

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from common import (CATEGORIES, FEATURES, METRICS_FILE, MODEL_FILE, NUMBERS,
                    TARGET, load_params, load_split)

params = load_params()
train, test = load_split()

# 1. Prepare the columns: fill missing values, turn groups into 0/1 columns
prepare = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), NUMBERS),
    ("categories", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                 OneHotEncoder(handle_unknown="ignore")), CATEGORIES),
])

# 2. The model. The settings come from params.json
forest = RandomForestClassifier(
    n_estimators=params["n_estimators"],     # number of trees
    max_depth=params["max_depth"],           # how deep one tree can grow
    random_state=42,                         # the same result every time
)

# 3. Preparation and model together in ONE object, so they cannot be mixed up later
model = make_pipeline(prepare, forest)
model.fit(train[FEATURES], train[TARGET])

# 4. Test with passengers that the model has never seen
prediction = model.predict(test[FEATURES])
metrics = {
    "accuracy": round(accuracy_score(test[TARGET], prediction), 4),
    "f1": round(f1_score(test[TARGET], prediction), 4),
    "train_rows": len(train),
    "test_rows": len(test),
    "n_estimators": params["n_estimators"],
    "max_depth": params["max_depth"],
}

# 5. Save
os.makedirs("models", exist_ok=True)
joblib.dump(model, MODEL_FILE)
with open(METRICS_FILE, "w") as file:
    json.dump(metrics, file, indent=2)
print(json.dumps(metrics, indent=2))
