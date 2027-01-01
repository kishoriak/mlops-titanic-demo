"""Tests for the DATA. They run before the training."""
import pandas as pd

from common import DATA_FILE, FEATURES, TARGET

data = pd.read_csv(DATA_FILE)


def test_all_columns_are_there():
    assert set(FEATURES + [TARGET]) <= set(data.columns)


def test_enough_rows():
    assert len(data) > 500


def test_target_is_only_0_and_1():
    assert set(data[TARGET]) == {0, 1}


def test_age_is_possible():
    assert data["age"].dropna().between(0, 100).all()
