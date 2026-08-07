import os

import joblib
import pandas as pd

from src.data_preprocessing import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    return model, scaler, encoders


def predict_single(customer, model=None, scaler=None, encoders=None):
    if model is None or scaler is None or encoders is None:
        model, scaler, encoders = load_artifacts()

    df = pd.DataFrame([customer])

    for col in CATEGORICAL_COLUMNS:
        df[col] = encoders[col].transform(df[col])

    feature_columns = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    df = df[feature_columns]
    scaled = scaler.transform(df)
    scaled_df = pd.DataFrame(scaled, columns=feature_columns, index=df.index)

    prediction = model.predict(scaled_df)[0]
    probability = model.predict_proba(scaled_df)[0][1]

    return {
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(probability), 4),
    }


def main():
    sample_customer = {
        "gender": "Female",
        "senior_citizen": 0,
        "tenure": 5,
        "contract_type": "Month-to-Month",
        "payment_method": "Electronic Check",
        "internet_service": "Fiber Optic",
        "tech_support": "No",
        "monthly_charges": 85.5,
        "total_charges": 430.0,
    }
    result = predict_single(sample_customer)
    print(result)


if __name__ == "__main__":
    main()
