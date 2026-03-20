"""
Data Preprocessing Module
==========================
Cleans raw data, scales features, splits into train/test sets.
"""

import logging
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

logger = logging.getLogger(__name__)


def preprocess_data(
    input_path: str = "/opt/airflow/data/raw/dataset.csv",
    output_dir: str = "/opt/airflow/data/processed"
) -> dict:
    logger.info("Starting data preprocessing...")
    try:
        df = pd.read_csv(input_path)
        logger.info(f"Loaded raw data: {df.shape}")

        null_counts = df.isnull().sum()
        if null_counts.any():
            df = df.fillna(df.median(numeric_only=True))
            logger.info("Null values filled with median")
        else:
            logger.info("No null values found")

        feature_cols = [c for c in df.columns if c not in ['target', 'target_name']]
        X = df[feature_cols]
        y = df['target']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        os.makedirs(output_dir, exist_ok=True)

        X_train_df = pd.DataFrame(X_train_scaled, columns=feature_cols)
        X_test_df = pd.DataFrame(X_test_scaled, columns=feature_cols)

        paths = {
            'X_train': os.path.join(output_dir, 'X_train.csv'),
            'X_test': os.path.join(output_dir, 'X_test.csv'),
            'y_train': os.path.join(output_dir, 'y_train.csv'),
            'y_test': os.path.join(output_dir, 'y_test.csv'),
            'scaler': os.path.join(output_dir, 'scaler.pkl'),
        }

        X_train_df.to_csv(paths['X_train'], index=False)
        X_test_df.to_csv(paths['X_test'], index=False)
        pd.Series(y_train.values, name='target').to_csv(paths['y_train'], index=False)
        pd.Series(y_test.values, name='target').to_csv(paths['y_test'], index=False)
        joblib.dump(scaler, paths['scaler'])

        logger.info(f"Processed data saved to: {output_dir}")
        return paths
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    preprocess_data()
