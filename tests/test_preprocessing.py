import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_data import generate_churn_data
from src.data_preprocessing import preprocess, split_data


def test_generate_churn_data_shape():
    df = generate_churn_data(n_samples=200, seed=1)
    assert len(df) == 200
    assert "churn" in df.columns


def test_generate_churn_data_labels():
    df = generate_churn_data(n_samples=200, seed=1)
    assert set(df["churn"].unique()).issubset({"Yes", "No"})


def test_preprocess_output_shapes():
    df = generate_churn_data(n_samples=300, seed=2)
    features, target, scaler, encoders = preprocess(df, fit=True)
    assert features.shape[0] == 300
    assert target.shape[0] == 300
    assert set(target.unique()).issubset({0, 1})


def test_split_data():
    df = generate_churn_data(n_samples=300, seed=3)
    features, target, scaler, encoders = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = split_data(features, target)
    assert len(X_train) + len(X_test) == 300
    assert len(y_train) + len(y_test) == 300
