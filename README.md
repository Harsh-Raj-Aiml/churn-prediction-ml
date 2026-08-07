# Customer Churn Prediction

A complete machine learning pipeline that predicts whether a telecom customer
will churn, based on account and service usage attributes. The project covers
synthetic data generation, preprocessing, model training and selection,
evaluation, a saved model artifact, and a Flask REST API for serving live
predictions.

## Project Structure

```
churn-prediction-ml/
├── api/
│   └── app.py                 REST API for serving predictions
├── data/
│   └── generate_data.py       Synthetic dataset generator
├── models/                    Trained model artifacts (created at runtime)
├── src/
│   ├── data_preprocessing.py  Encoding, scaling, train/test split
│   ├── train_model.py         Model training and selection
│   ├── evaluate.py            Metrics, confusion matrix, feature importance
│   └── predict.py             Single-record prediction helper
├── tests/
│   ├── test_preprocessing.py
│   └── test_model.py
├── main.py                    End-to-end pipeline entry point
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

The pipeline generates a synthetic customer churn dataset with 5000 records
on first run. Features include tenure, contract type, payment method,
internet service, tech support status, monthly charges, total charges,
gender, and senior citizen status. The target column is `churn` (Yes/No).

## Setup

```bash
git clone https://github.com/Harsh-Raj-Aiml/churn-prediction-ml.git
cd churn-prediction-ml
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Pipeline

Run the full pipeline (data generation, training, evaluation) with a single
command:

```bash
python main.py
```

This will:
1. Generate `data/churn_data.csv` if it does not already exist.
2. Train a Logistic Regression model and a Random Forest model.
3. Select the model with the higher F1 score.
4. Save the model, scaler, and encoders to `models/`.
5. Print classification metrics and save evaluation plots to `reports/`.

## Making a Single Prediction

```bash
python -m src.predict
```

Or import the helper directly:

```python
from src.predict import predict_single

customer = {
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

result = predict_single(customer)
print(result)
```

## Running the API

```bash
python api/app.py
```

The API starts on `http://localhost:5000`.

### Health Check

```bash
curl http://localhost:5000/health
```

### Prediction Endpoint

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "senior_citizen": 0,
    "tenure": 5,
    "contract_type": "Month-to-Month",
    "payment_method": "Electronic Check",
    "internet_service": "Fiber Optic",
    "tech_support": "No",
    "monthly_charges": 85.5,
    "total_charges": 430.0
  }'
```

Response:

```json
{
  "churn_prediction": "Yes",
  "churn_probability": 0.7421
}
```

## Running Tests

```bash
pytest tests/
```

## Models Used

- Logistic Regression
- Random Forest Classifier

The pipeline trains both and automatically selects the one with the higher
F1 score on the held-out test set.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Flask, joblib, matplotlib, seaborn,
pytest

## License

This project is licensed under the MIT License. See the LICENSE file for
details.
