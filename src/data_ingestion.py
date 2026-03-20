"""
Data Ingestion Module
=====================
Loads raw data and saves it to data/raw/ for the next pipeline step.
"""

import logging
import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

logger = logging.getLogger(__name__)


def ingest_data(output_path: str = "/opt/airflow/data/raw/dataset.csv") -> str:
    logger.info("Starting data ingestion...")
    try:
        data = load_breast_cancer()
        df = pd.DataFrame(data.data, columns=data.feature_names)
        df['target'] = data.target
        df['target_name'] = df['target'].map({0: 'malignant', 1: 'benign'})
        logger.info(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.info(f"Class distribution:\n{df['target_name'].value_counts()}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Raw data saved to: {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Data ingestion failed: {str(e)}")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_data()
