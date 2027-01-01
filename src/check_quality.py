"""Quality gate: stop the pipeline if the model is not good enough."""
import json
import sys

from common import METRICS_FILE, load_params

with open(METRICS_FILE) as file:
    accuracy = json.load(file)["accuracy"]
minimum = load_params()["min_accuracy"]

print(f"accuracy: {accuracy}   minimum: {minimum}")
if accuracy < minimum:
    print("FAILED: the model is not good enough")
    sys.exit(1)                              # 1 = error: GitHub Actions stops here
print("PASSED: the model can be released")
