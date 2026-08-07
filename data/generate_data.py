import os
import numpy as np
import pandas as pd


def generate_churn_data(n_samples=5000, seed=42):
    rng = np.random.default_rng(seed)

    customer_id = np.arange(100000, 100000 + n_samples)
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    tenure = rng.integers(0, 73, size=n_samples)
    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n_samples,
        p=[0.55, 0.24, 0.21],
    )
    payment_method = rng.choice(
        ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"],
        size=n_samples,
    )
    internet_service = rng.choice(
        ["DSL", "Fiber Optic", "No"], size=n_samples, p=[0.35, 0.45, 0.20]
    )
    tech_support = rng.choice(["Yes", "No"], size=n_samples, p=[0.4, 0.6])

    base_monthly = rng.normal(65, 25, size=n_samples)
    base_monthly = np.clip(base_monthly, 18, 120)
    monthly_charges = np.round(base_monthly, 2)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 50, size=n_samples), 2)
    total_charges = np.clip(total_charges, 0, None)

    churn_score = (
        -0.04 * tenure
        + 0.015 * monthly_charges
        + np.where(contract_type == "Month-to-Month", 1.4, 0.0)
        + np.where(contract_type == "One Year", 0.3, 0.0)
        + np.where(internet_service == "Fiber Optic", 0.5, 0.0)
        + np.where(tech_support == "No", 0.6, 0.0)
        + np.where(senior_citizen == 1, 0.3, 0.0)
        + np.where(payment_method == "Electronic Check", 0.4, 0.0)
        + rng.normal(0, 1.0, size=n_samples)
    )

    churn_prob = 1 / (1 + np.exp(-churn_score))
    churn = (rng.random(n_samples) < churn_prob).astype(int)
    churn_labels = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "gender": gender,
            "senior_citizen": senior_citizen,
            "tenure": tenure,
            "contract_type": contract_type,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "tech_support": tech_support,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "churn": churn_labels,
        }
    )
    return df


def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "churn_data.csv")
    df = generate_churn_data()
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} rows at {output_path}")


if __name__ == "__main__":
    main()
