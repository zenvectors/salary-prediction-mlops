"""Initialize the local MLflow registry from the committed model artifacts."""
import os
from pathlib import Path

import mlflow
import mlflow.catboost
from catboost import CatBoostRegressor
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

ROOT = Path(__file__).resolve().parent.parent
NAME = 'salary_prediction_model'


def main():
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
    client = MlflowClient()
    try:
        existing = client.search_model_versions(f"name = '{NAME}'")
    except MlflowException as exc:
        if exc.error_code != 'RESOURCE_DOES_NOT_EXIST':
            raise
        existing = []
    if existing:
        print('Model versions already exist:', [v.version for v in existing])
        print('No new version registered.')
        return

    mlflow.set_experiment('salary_prediction')
    model = CatBoostRegressor()
    model.load_model(str(ROOT / 'artifacts' / 'best_model.cbm'))

    with mlflow.start_run(run_name='bootstrap_catboost_depth_8'):
        mlflow.log_params(model.get_params())
        mlflow.log_artifact(str(ROOT / 'artifacts' / 'preprocessor.joblib'))
        info = mlflow.catboost.log_model(model, name='catboost_model')
        mv = mlflow.register_model(info.model_uri, NAME)
        print('Registered version:', mv.version)
        print('Run the release pipeline to assign champion.')


if __name__ == '__main__':
    main()
