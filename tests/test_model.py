import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generate_data import generate_churn_data
from src.data_preprocessing import preprocess, split_data
from src.train_model import get_candidate_models


def test_candidate_models_exist():
    models = get_candidate_models()
    assert "logistic_regression" in models
    assert "random_forest" in models


def test_model_can_fit_and_predict():
    df = generate_churn_data(n_samples=400, seed=7)
    features, target, scaler, encoders = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = split_data(features, target)

    models = get_candidate_models()
    for model in models.values():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        assert len(predictions) == len(y_test)
        assert set(predictions).issubset({0, 1})
