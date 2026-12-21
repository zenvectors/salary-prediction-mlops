import os
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostRegressor


BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / 'artifacts'

MODEL_SOURCE = os.getenv('MODEL_SOURCE', 'local')
MODEL_VERSION = 'local'


if MODEL_SOURCE == 'mlflow':
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(
        os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
    )

    client = MlflowClient()

    model_version = client.get_model_version_by_alias(
        'salary_prediction_model',
        'champion'
    )
    MODEL_VERSION = str(model_version.version)

    model = mlflow.catboost.load_model(
        f'models:/salary_prediction_model/{model_version.version}'
    )

    preprocessor_path = mlflow.artifacts.download_artifacts(
        run_id=model_version.run_id,
        artifact_path='preprocessor.joblib'
    )

    preprocessor = joblib.load(preprocessor_path)

else:
    preprocessor = joblib.load(
        ARTIFACTS_DIR / 'preprocessor.joblib'
    )

    model = CatBoostRegressor()

    model.load_model(
        str(ARTIFACTS_DIR / 'best_model.cbm')
    )


def predict_salary(data):
    df = pd.DataFrame([data])

    df = df[preprocessor.feature_names_in_]

    numeric_columns = [
        'company_size',
        'employee_count',
        'follower_count',
        'benefits_count'
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column]).astype(float)

    processed_data = preprocessor.transform(df)

    prediction = model.predict(processed_data)[0]

    return float(prediction)