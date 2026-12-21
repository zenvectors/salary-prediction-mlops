import os
import mlflow
from mlflow import MlflowClient

from src.quality_gate import quality_gate

mlflow.set_tracking_uri(
    os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
)

MODEL_NAME = 'salary_prediction_model'


def promote_model(version):
    if not quality_gate():
        raise SystemExit('Quality Gate failed')

    client = MlflowClient()

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias='champion',
        version=version
    )

    print(f'Model version {version} promoted to champion')


if __name__ == '__main__':
    promote_model(version=1)