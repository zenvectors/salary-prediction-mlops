from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_version():
    response = client.get('/version')
    assert response.status_code == 200
    assert response.json()['model_version']


def test_request_metadata():
    result = client.post('/predict', json={'title': 'Data Analyst'})
    assert result.status_code == 200
    assert result.json()['request_id'] == result.headers['X-Request-ID']
    assert result.json()['model_version'] == client.get('/version').json()['model_version']


def test_unsafe_input():
    for data in ({'title': '   '}, {'title': 'Analyst', 'employee_count': -10},
                 {'title': 'Analyst', 'remote_allowed': 2}):
        result = client.post('/predict', json=data)
        assert result.status_code == 422
        assert 'X-Request-ID' in result.headers
