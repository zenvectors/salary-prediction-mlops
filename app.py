import logging
import json
import time
import uuid

from fastapi import FastAPI, Request
from pydantic import BaseModel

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


class Vacancy(BaseModel):
    title: str
    location: str | None = None
    company_name: str | None = None
    formatted_experience_level: str | None = None
    formatted_work_type: str | None = None
    remote_allowed: int = 0
    company_size: float | None = None
    company_industry: str | None = None
    speciality: str | None = None
    employee_count: float | None = None
    follower_count: float | None = None
    job_industry: str | None = None
    skill_name: str | None = None
    benefits: str | None = None
    benefits_count: float | None = None


@app.middleware('http')
async def monitor_requests(request: Request, call_next):
    if request.url.path != '/predict':
        return await call_next(request)

    request_id = str(uuid.uuid4())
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
            'model_source': MODEL_SOURCE,
            'model_version': MODEL_VERSION
        }))


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/metrics')
def get_metrics():
    requests = metrics['requests']
    successful = metrics['successful_predictions']

    return {
        'model_source': MODEL_SOURCE,
        'model_version': MODEL_VERSION,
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
async def predict(vacancy: Vacancy):
    salary = predict_salary(vacancy.model_dump())

    metrics['successful_predictions'] += 1
    metrics['total_predicted_salary'] += salary

    return {
        'predicted_salary': round(salary, 2),
        'currency': 'USD'
    }