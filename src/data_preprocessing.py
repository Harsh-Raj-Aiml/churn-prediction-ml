import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

CATEGORICAL_COLUMNS = [
    "gender",
    "contract_type",
    "payment_method",
    "internet_service",
    "tech_support",
]
NUMERIC_COLUMNS = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
TARGET_COLUMN = "churn"


def load_data(path):
    return pd.read_csv(path)


def encode_features(df, encoders=None):
    df = df.copy()
    fit_mode = encoders is None
    if fit_mode:
        encoders = {}

    for col in CATEGORICAL_COLUMNS:
        if fit_mode:
            encoder = LabelEncoder()
            df[col] = encoder.fit_transform(df[col])
            encoders[col] = encoder
        else:
            encoder = encoders[col]
            df[col] = encoder.transform(df[col])

    return df, encoders


def preprocess(df, scaler=None, encoders=None, fit=True):
    df = df.drop(columns=["customer_id"], errors="ignore")

    target = None
    if TARGET_COLUMN in df.columns:
        target = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
        df = df.drop(columns=[TARGET_COLUMN])

    df, encoders = encode_features(df, encoders=None if fit else encoders)

    feature_columns = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    df = df[feature_columns]

    if fit:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(df)
    else:
        scaled = scaler.transform(df)

    features = pd.DataFrame(scaled, columns=feature_columns, index=df.index)
    return features, target, scaler, encoders


def split_data(features, target, test_size=0.2, random_state=42):
    return train_test_split(
        features, target, test_size=test_size, random_state=random_state, stratify=target
    )
