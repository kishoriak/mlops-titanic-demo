"""Put the trained model into the MLflow model registry as a new version."""
import json
import logging

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from common import FEATURES, METRICS_FILE, MODEL_FILE, load_split

logging.getLogger("mlflow").setLevel(logging.ERROR)  # show only important messages
NAME = "titanic-model"
mlflow.set_tracking_uri("sqlite:///mlflow.db")       # a small database file in this folder
mlflow.set_experiment("titanic")
client = mlflow.MlflowClient()

model = joblib.load(MODEL_FILE)
with open(METRICS_FILE) as file:
    metrics = json.load(file)
example = load_split()[0][FEATURES].head(3).astype({"pclass": "float", "sibsp": "float",
                                                    "parch": "float"})

# 1. Save the run: settings, metrics and model
with mlflow.start_run():
    mlflow.log_params({name: metrics[name] for name in ["n_estimators", "max_depth"]})
    mlflow.log_metrics({name: metrics[name] for name in ["accuracy", "f1"]})
    info = mlflow.sklearn.log_model(
        model, name="model", registered_model_name=NAME,
        signature=infer_signature(example, model.predict(example)),
        serialization_format="cloudpickle")
version = info.registered_model_version
client.set_model_version_tag(NAME, version, "accuracy", metrics["accuracy"])
print(f"registered: {NAME} version {version}, accuracy {metrics['accuracy']}")

# 2. Compare with the champion (= the model that is in use now)
try:
    champion = client.get_model_version_by_alias(NAME, "champion")
    best = float(champion.tags["accuracy"])
    print(f"champion now: version {champion.version}, accuracy {best}")
except MlflowException:
    best = -1                                        # there is no champion yet

# 3. Only a better model becomes the new champion
if metrics["accuracy"] > best:
    client.set_registered_model_alias(NAME, "champion", version)
    print(f"version {version} is the new champion")
else:
    print("the old champion stays")
