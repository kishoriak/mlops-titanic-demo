"""Things that all the other programs use."""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

NUMBERS = ["age", "sibsp", "parch", "fare"]          # columns with numbers
CATEGORIES = ["pclass", "sex", "embarked"]           # columns with groups
FEATURES = NUMBERS + CATEGORIES
TARGET = "survived"                                  # 1 = survived, 0 = died

DATA_FILE = "data/titanic.csv"
MODEL_FILE = "models/model.joblib"
METRICS_FILE = "models/metrics.json"


def load_params():
    with open("params.json") as file:
        return json.load(file)


def load_split():
    """Read the data and split it. random_state makes the split the same every time."""
    data = pd.read_csv(DATA_FILE)
    return train_test_split(data, test_size=0.2, random_state=42, stratify=data[TARGET])
