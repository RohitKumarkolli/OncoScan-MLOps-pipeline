"""
Model Training Module
======================
Trains a RandomForest classifier with GridSearchCV. Logs to MLflow.
"""

import logging
import os
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
from datetime import datetime

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "breast_cancer_classification"


def train_model(
    processed_dir: str = "/opt/airflow/data/processed",
    model_output_dir: str = "/opt/airflow/models"
) -> dict:
    logger.info("Starting model training...")
    try:
        X_train = pd.read_csv(os.path.join(processed_dir, 'X_train_engineered.csv'))
        y_train = pd.read_csv(os.path.join(processed_dir, 'y_train.csv')).squeeze()

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)

        with mlflow.start_run(run_name=f"rf_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
            run_id = run.info.run_id
            logger.info(f"MLflow Run ID: {run_id}")

            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5],
                'random_state': [42]
            }
            mlflow.log_param("model_type", "RandomForestClassifier")
            mlflow.log_param("train_samples", X_train.shape[0])
            mlflow.log_param("n_features", X_train.shape[1])

            grid_search = GridSearchCV(
                RandomForestClassifier(), param_grid,
                cv=5, scoring='accuracy', n_jobs=-1
            )
            grid_search.fit(X_train, y_train)

            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_

            for k, v in best_params.items():
                mlflow.log_param(f"best_{k}", v)

            cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)
            mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
            mlflow.log_metric("cv_std_accuracy", cv_scores.std())

            logger.info(f"CV Accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

            os.makedirs(model_output_dir, exist_ok=True)
            model_path = os.path.join(model_output_dir, 'model.pkl')
            joblib.dump(best_model, model_path)

            mlflow.sklearn.log_model(best_model, "random_forest_model",
                                     registered_model_name="BreastCancerClassifier")

            fi = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
            fi_path = os.path.join(model_output_dir, 'feature_importance.csv')
            fi.to_csv(fi_path, header=['importance'])
            mlflow.log_artifact(fi_path)

            with open(os.path.join(model_output_dir, 'mlflow_run_id.txt'), 'w') as f:
                f.write(run_id)

            logger.info("Model training completed!")
            return {'model_path': model_path, 'run_id': run_id,
                    'cv_accuracy': cv_scores.mean()}
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_model()
