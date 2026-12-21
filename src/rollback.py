import os
import sys

from mlflow import MlflowClient


MODEL_NAME = 'salary_prediction_model'

client = MlflowClient(
    os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000')
)


def rollback(version):
    current = client.get_model_version_by_alias(
        MODEL_NAME, 'champion'
    ).version

    client.set_registered_model_alias(
        MODEL_NAME, 'champion', version
    )

    print(f'Rollback: version {current} -> version {version}')


if __name__ == '__main__':
    rollback(sys.argv[1])