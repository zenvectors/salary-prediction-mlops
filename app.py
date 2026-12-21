from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_salary


app = FastAPI(title='Salary Prediction Service')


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


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict')
def predict(vacancy: Vacancy):
    salary = predict_salary(vacancy.model_dump())

    return {
        'predicted_salary': round(salary, 2),
        'currency': 'USD'
    }