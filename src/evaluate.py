"""
Model Evaluation Module
========================
Evaluates on test set and logs all metrics to MLflow.
"""

import logging
import os
import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib

logger = logging.getLogger(__name__)
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")


def evaluate_model(
    processed_dir: str = "/opt/airflow/data/processed",
    model_dir: str = "/opt/airflow/models"
) -> dict:
    logger.info("Starting model evaluation...")
    try:
        X_test = pd.read_csv(os.path.join(processed_dir, 'X_test_engineered.csv'))
        y_test = pd.read_csv(os.path.join(processed_dir, 'y_test.csv')).squeeze()

        model = joblib.load(os.path.join(model_dir, 'model.pkl'))
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            'test_accuracy': accuracy_score(y_test, y_pred),
            'test_precision': precision_score(y_test, y_pred, average='weighted'),
            'test_recall': recall_score(y_test, y_pred, average='weighted'),
            'test_f1_score': f1_score(y_test, y_pred, average='weighted'),
            'test_roc_auc': roc_auc_score(y_test, y_proba),
        }

        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=['malignant', 'benign'])
        logger.info(f"\nConfusion Matrix:\n{cm}")
        logger.info(f"\nClassification Report:\n{report}")

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        run_id_path = os.path.join(model_dir, 'mlflow_run_id.txt')

        if os.path.exists(run_id_path):
            with open(run_id_path) as f:
                run_id = f.read().strip()
            with mlflow.start_run(run_id=run_id):
                for k, v in metrics.items():
                    mlflow.log_metric(k, v)
                report_path = os.path.join(model_dir, 'classification_report.txt')
                with open(report_path, 'w') as f:
                    f.write(f"Accuracy:  {metrics['test_accuracy']:.4f}\n")
                    f.write(f"Precision: {metrics['test_precision']:.4f}\n")
                    f.write(f"Recall:    {metrics['test_recall']:.4f}\n")
                    f.write(f"F1 Score:  {metrics['test_f1_score']:.4f}\n")
                    f.write(f"ROC AUC:   {metrics['test_roc_auc']:.4f}\n\n")
                    f.write(f"Confusion Matrix:\n{cm}\n\n")
                    f.write(f"Classification Report:\n{report}\n")
                mlflow.log_artifact(report_path)
                tag = "APPROVED" if metrics['test_accuracy'] >= 0.90 else "NEEDS_REVIEW"
                mlflow.set_tag("model_status", tag)
                logger.info(f"Model status: {tag}")

        logger.info("Model evaluation completed!")
        return metrics
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluate_model()
