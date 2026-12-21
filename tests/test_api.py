from fastapi.testclient import TestClient
from app import app
import math

client = TestClient(app)

vacancy = {
    "title": "Data Analyst",
    "location": "New York, NY",
    "company_name": "Example Company",
    "formatted_experience_level": "Entry level",
    "formatted_work_type": "Full-time",
    "remote_allowed": 1,
    "company_size": 5,
    "company_industry": "Technology, Information and Internet",
    "speciality": "Data Analytics, Business Intelligence",
    "employee_count": 500,
    "follower_count": 10000,
    "job_industry": "Technology, Information and Internet",
    "skill_name": "SQL, Python, Data Analysis",
    "benefits": "Medical insurance",
    "benefits_count": 1
}


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict():
    response = client.post("/predict", json=vacancy)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_salary" in result
    assert math.isfinite(result["predicted_salary"])
    assert result["predicted_salary"] > 0
    assert result["currency"] == "USD"


def test_missing_values():
    data = vacancy.copy()

    data["benefits"] = None
    data["benefits_count"] = None
    data["employee_count"] = None

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert math.isfinite(response.json()["predicted_salary"])


def test_invalid_input():
    data = vacancy.copy()

    data["employee_count"] = "incorrect"

    response = client.post("/predict", json=data)

    assert response.status_code == 422