import os

from data.generate_data import main as generate_data_main
from src.evaluate import evaluate_model, plot_feature_importance
from src.train_model import train_and_select_best

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "churn_data.csv")


def run_pipeline():
    if not os.path.exists(DATA_PATH):
        print("Generating synthetic dataset...")
        generate_data_main()

    print("Training candidate models...")
    summary = train_and_select_best(DATA_PATH)

    print(f"\nBest model selected: {summary['best_model_name']}")
    for name, metrics in summary["results"].items():
        print(f"{name}: accuracy={metrics['accuracy']:.4f} f1_score={metrics['f1_score']:.4f}")

    X_test, y_test = summary["test_data"]

    import joblib

    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models", "churn_model.pkl"
    )
    best_model = joblib.load(model_path)

    print("\nEvaluation on test set:")
    evaluate_model(best_model, X_test, y_test)
    plot_feature_importance(best_model, list(X_test.columns))


if __name__ == "__main__":
    run_pipeline()
