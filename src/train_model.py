import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data_preprocessing import load_data, preprocess, split_data

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def get_candidate_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=42
        ),
    }


def train_and_select_best(data_path):
    df = load_data(data_path)
    features, target, scaler, encoders = preprocess(df, fit=True)
    X_train, X_test, y_train, y_test = split_data(features, target)

    best_model = None
    best_score = -1
    best_name = None
    results = {}

    for name, model in get_candidate_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = f1_score(y_test, predictions)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = {"f1_score": score, "accuracy": accuracy}

        if score > best_score:
            best_score = score
            best_model = model
            best_name = name

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, "churn_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))

    return {
        "best_model_name": best_name,
        "results": results,
        "test_data": (X_test, y_test),
    }


def main():
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "churn_data.csv"
    )
    summary = train_and_select_best(data_path)
    print(f"Best model: {summary['best_model_name']}")
    for name, metrics in summary["results"].items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f} f1_score={metrics['f1_score']:.4f}")
    print(f"Model artifacts saved to {MODELS_DIR}")


if __name__ == "__main__":
    main()
