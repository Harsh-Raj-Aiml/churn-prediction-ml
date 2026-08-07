import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def evaluate_model(model, X_test, y_test, save_plot=True):
    predictions = model.predict(X_test)
    report = classification_report(y_test, predictions, target_names=["No Churn", "Churn"])
    matrix = confusion_matrix(y_test, predictions)

    print(report)
    print("Confusion Matrix:")
    print(matrix)

    if save_plot:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix, display_labels=["No Churn", "Churn"]
        )
        display.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title("Confusion Matrix - Churn Prediction")
        fig.tight_layout()
        output_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Confusion matrix plot saved to {output_path}")

    return report, matrix


def plot_feature_importance(model, feature_names, save_plot=True):
    if not hasattr(model, "feature_importances_"):
        print("Selected model does not expose feature importances.")
        return None

    importances = model.feature_importances_
    order = importances.argsort()[::-1]
    sorted_features = [feature_names[i] for i in order]
    sorted_importances = importances[order]

    if save_plot:
        os.makedirs(REPORTS_DIR, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=sorted_importances, y=sorted_features, ax=ax, color="steelblue")
        ax.set_title("Feature Importance - Churn Prediction")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        output_path = os.path.join(REPORTS_DIR, "feature_importance.png")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Feature importance plot saved to {output_path}")

    return dict(zip(sorted_features, sorted_importances))
