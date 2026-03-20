"""
Feature Engineering Module
===========================
Creates new features from existing ones to improve model performance.
"""

import logging
import os
import pandas as pd

logger = logging.getLogger(__name__)


def engineer_features(
    processed_dir: str = "/opt/airflow/data/processed",
    output_dir: str = "/opt/airflow/data/processed"
) -> dict:
    logger.info("Starting feature engineering...")
    try:
        X_train = pd.read_csv(os.path.join(processed_dir, 'X_train.csv'))
        X_test = pd.read_csv(os.path.join(processed_dir, 'X_test.csv'))

        logger.info(f"Loaded data: train={X_train.shape}, test={X_test.shape}")
        original_count = X_train.shape[1]

        mean_cols = [c for c in X_train.columns if 'mean' in c]
        error_cols = [c for c in X_train.columns if 'error' in c]
        worst_cols = [c for c in X_train.columns if 'worst' in c]

        for df in [X_train, X_test]:
            if mean_cols:
                df['agg_mean_of_means'] = df[mean_cols].mean(axis=1)
                df['agg_std_of_means'] = df[mean_cols].std(axis=1)
            if error_cols:
                df['agg_mean_of_errors'] = df[error_cols].mean(axis=1)
            if worst_cols:
                df['agg_mean_of_worsts'] = df[worst_cols].mean(axis=1)
                df['agg_max_of_worsts'] = df[worst_cols].max(axis=1)
            if 'radius mean' in df.columns and 'texture mean' in df.columns:
                df['radius_texture_interaction'] = df['radius mean'] * df['texture mean']
            if 'area mean' in df.columns and 'smoothness mean' in df.columns:
                df['area_smoothness_ratio'] = df['area mean'] / (df['smoothness mean'] + 1e-8)
            if 'radius mean' in df.columns:
                df['radius_mean_squared'] = df['radius mean'] ** 2

        logger.info(f"Engineered {X_train.shape[1] - original_count} new features")

        os.makedirs(output_dir, exist_ok=True)
        paths = {
            'X_train_eng': os.path.join(output_dir, 'X_train_engineered.csv'),
            'X_test_eng': os.path.join(output_dir, 'X_test_engineered.csv'),
        }
        X_train.to_csv(paths['X_train_eng'], index=False)
        X_test.to_csv(paths['X_test_eng'], index=False)

        logger.info(f"Engineered features saved")
        return paths
    except Exception as e:
        logger.error(f"Feature engineering failed: {str(e)}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engineer_features()
