"""Create two files with 'new' passengers for the monitoring demo."""
from common import FEATURES, TARGET, load_split

_, test = load_split()

# File 1: normal passengers, similar to the training data
normal = test.sample(300, replace=True, random_state=1)[FEATURES + [TARGET]]
normal.to_csv("data/new_normal.csv", index=False)

# File 2: the world has changed: older passengers, higher prices, more women
weights = test["sex"].map({"female": 4, "male": 1})
drift = test.sample(300, replace=True, random_state=2, weights=weights)[FEATURES + [TARGET]]
drift["age"] = (drift["age"] + 15).clip(upper=80)
drift["fare"] = (drift["fare"] * 2).round(2)
drift.to_csv("data/new_drift.csv", index=False)
print("created data/new_normal.csv and data/new_drift.csv")
