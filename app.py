import logging
import json
import time
import uuid
import hashlib
from pathlib import Path

from fastapi import FastAPI, Request
from src.schema import Vacancy

from src.predict import (
    predict_salary,
    MODEL_SOURCE,
    MODEL_VERSION
)


app = FastAPI(title='Salary Prediction Service')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('salary_service')

metrics = {
    'requests': 0,
    'successful_predictions': 0,
    'errors': 0,
    'total_latency_ms': 0.0,
    'total_predicted_salary': 0.0
}


def version_id():
    if MODEL_SOURCE == 'mlflow':
        return str(MODEL_VERSION)
    # Hash both artifacts: a model and its preprocessor together define the release.
    digest = hashlib.sha256()
    for name in ('best_model.cbm', 'preprocessor.joblib'):
        with (Path(__file__).resolve().parent / 'artifacts' / name).open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
    return 'local-' + digest.hexdigest()[:12]


RELEASE_VERSION = version_id()


@app.middleware('http')
async def monitor_requests(request: Request, call_next):
    if request.url.path != '/predict':
        return await call_next(request)

    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    metrics['requests'] += 1
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers['X-Request-ID'] = request_id
        return response

    finally:
        latency = (time.perf_counter() - start) * 1000

        metrics['total_latency_ms'] += latency

        if status_code >= 400:
            metrics['errors'] += 1

        logger.info(json.dumps({
            'request_id': request_id,
            'endpoint': '/predict',
            'status_code': status_code,
            'latency_ms': round(latency, 2),
            'predicted_salary': getattr(request.state, 'predicted_salary', None),
            'model_source': MODEL_SOURCE,
            'model_version': RELEASE_VERSION
        }))


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/version')
def version():
    return {'model_source': MODEL_SOURCE, 'model_version': RELEASE_VERSION}


@app.get('/metrics')
def get_metrics():
    requests = metrics['requests']
    successful = metrics['successful_predictions']

    return {
        'model_source': MODEL_SOURCE,
        'model_version': RELEASE_VERSION,
        'requests': requests,
        'successful_predictions': successful,
        'errors': metrics['errors'],
        'error_rate': round(
            metrics['errors'] / max(requests, 1), 4
        ),
        'average_latency_ms': round(
            metrics['total_latency_ms'] / max(requests, 1), 2
        ),
        'average_predicted_salary': round(
            metrics['total_predicted_salary'] / max(successful, 1), 2
        )
    }


@app.post('/predict')
async def predict(vacancy: Vacancy, request: Request):
    salary = predict_salary(vacancy.model_dump())

    request.state.predicted_salary = round(salary, 2)
    metrics['successful_predictions'] += 1
    metrics['total_predicted_salary'] += salary

    return {
        'predicted_salary': round(salary, 2),
        'currency': 'USD',
        'model_version': RELEASE_VERSION,
        'request_id': request.state.request_id
    }