import os
import sys

from flask import Flask, jsonify, request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import load_artifacts, predict_single

app = Flask(__name__)

model, scaler, encoders = None, None, None


def ensure_artifacts_loaded():
    global model, scaler, encoders
    if model is None:
        model, scaler, encoders = load_artifacts()


REQUIRED_FIELDS = [
    "gender",
    "senior_citizen",
    "tenure",
    "contract_type",
    "payment_method",
    "internet_service",
    "tech_support",
    "monthly_charges",
    "total_charges",
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    ensure_artifacts_loaded()

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        return jsonify({"error": f"Missing required fields: {missing}"}), 400

    try:
        result = predict_single(payload, model=model, scaler=scaler, encoders=encoders)
    except Exception as error:
        return jsonify({"error": str(error)}), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
