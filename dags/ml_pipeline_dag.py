"""
ML Pipeline DAG
================
Orchestrates the end-to-end machine learning pipeline.
"""

import logging
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.data_ingestion import ingest_data
from src.preprocessing import preprocess_data
from src.feature_engineering import engineer_features
from src.train import train_model
from src.evaluate import evaluate_model

logger = logging.getLogger(__name__)

default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=2),
    'execution_timeout': timedelta(minutes=30),
}

with DAG(
    dag_id='ml_pipeline',
    default_args=default_args,
    description='End-to-end ML pipeline: ingest → preprocess → engineer → train → evaluate',
    schedule_interval='@daily',
    catchup=False,
    max_active_runs=1,
    tags=['ml', 'classification', 'breast-cancer', 'mlflow'],
) as dag:

    task_ingest = PythonOperator(
        task_id='data_ingestion',
        python_callable=ingest_data,
        op_kwargs={'output_path': '/opt/airflow/data/raw/dataset.csv'},
    )

    task_preprocess = PythonOperator(
        task_id='data_preprocessing',
        python_callable=preprocess_data,
        op_kwargs={
            'input_path': '/opt/airflow/data/raw/dataset.csv',
            'output_dir': '/opt/airflow/data/processed'
        },
    )

    task_features = PythonOperator(
        task_id='feature_engineering',
        python_callable=engineer_features,
        op_kwargs={
            'processed_dir': '/opt/airflow/data/processed',
            'output_dir': '/opt/airflow/data/processed'
        },
    )

    task_train = PythonOperator(
        task_id='model_training',
        python_callable=train_model,
        op_kwargs={
            'processed_dir': '/opt/airflow/data/processed',
            'model_output_dir': '/opt/airflow/models'
        },
        execution_timeout=timedelta(minutes=20),
    )

    task_evaluate = PythonOperator(
        task_id='model_evaluation',
        python_callable=evaluate_model,
        op_kwargs={
            'processed_dir': '/opt/airflow/data/processed',
            'model_dir': '/opt/airflow/models'
        },
    )

    task_ingest >> task_preprocess >> task_features >> task_train >> task_evaluate
