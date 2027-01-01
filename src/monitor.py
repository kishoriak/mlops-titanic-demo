"""Drift detection: compare new passengers with the training data (PSI)."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score

from common import CATEGORIES, FEATURES, MODEL_FILE, NUMBERS, TARGET, load_split

LIMIT = 0.2                                  # PSI above 0.2 = strong drift


def psi(old, new):
    """PSI = sum of (new share - old share) * ln(new share / old share)"""
    old = np.clip(old, 0.001, None)          # 0.001 instead of 0, because ln(0) is not possible
    new = np.clip(new, 0.001, None)
    return float(np.sum((new - old) * np.log(new / old)))


def shares_numbers(old, new):
    edges = np.unique(old.quantile([0, 0.2, 0.4, 0.6, 0.8, 1]))      # 5 groups of equal size
    edges[0], edges[-1] = -np.inf, np.inf
    share = lambda s: pd.cut(s, edges).value_counts(normalize=True, sort=False).to_numpy()
    return share(old), share(new)


def shares_categories(old, new):
    groups = sorted(set(old.dropna()) | set(new.dropna()))
    share = lambda s: s.value_counts(normalize=True).reindex(groups, fill_value=0).to_numpy()
    return share(old), share(new)


input_file = sys.argv[1] if len(sys.argv) > 1 else "data/new_normal.csv"
reference, _ = load_split()                  # the training data
new = pd.read_csv(input_file)
model = joblib.load(MODEL_FILE)

lines = [f"# Drift report for {input_file}", "", "| Feature | PSI | KS p-value | Result |",
         "|---|---|---|---|"]
drifted = []
for column in FEATURES:
    if column in NUMBERS:
        value = psi(*shares_numbers(reference[column], new[column]))
        p_value = f"{ks_2samp(reference[column].dropna(), new[column].dropna()).pvalue:.3f}"
    else:
        value = psi(*shares_categories(reference[column], new[column]))
        p_value = "-"                        # the KS test is only for numbers
    result = "DRIFT" if value > LIMIT else ("watch" if value > 0.1 else "ok")
    if result == "DRIFT":
        drifted.append(column)
    lines.append(f"| {column} | {value:.3f} | {p_value} | {result} |")

old_rate = model.predict(reference[FEATURES]).mean()
prediction = model.predict(new[FEATURES])
new_rate = prediction.mean()
lines += ["", f"Predicted survivors: training data {old_rate:.1%}, new data {new_rate:.1%}"]
if TARGET in new:                            # only possible if we know the true answers
    lines.append(f"\nAccuracy on the new data: {accuracy_score(new[TARGET], prediction):.3f}")
lines += ["", f"**Drift found: {', '.join(drifted) if drifted else 'no'}**"]

report = "\n".join(lines)
os.makedirs("reports", exist_ok=True)
with open("reports/drift_report.md", "w") as file:
    file.write(report + "\n")
print(report)

# Tell GitHub Actions the result, so that the next steps can use it
if "GITHUB_OUTPUT" in os.environ:
    with open(os.environ["GITHUB_OUTPUT"], "a") as file:
        file.write(f"drift={'true' if drifted else 'false'}\n")
