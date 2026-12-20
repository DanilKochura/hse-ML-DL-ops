import pickle

import pytest
from fastapi.testclient import TestClient

import app.app as api

@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(trained_pipeline, file)

    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def listing(prepared_data):
    row = prepared_data[0].iloc[0].to_dict()
    row["beds"] = int(row["beds"])
    return row


# проверяем что сервис живой
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

# проверяем наличие и совпадение предсказания
def test_predict(client, listing, trained_pipeline, prepared_data):
    expected = trained_pipeline.predict(prepared_data[0].iloc[:1])[0]

    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json()["price"] == pytest.approx(expected)

# првоеряем валидацию запроса
def test_missing_field(client, listing):
    del listing["latitude"]
    response = client.post("/predict", json=listing)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "latitude"]

# и валидацию знченией
def test_invalid_input(client, listing):
    listing["accommodates"] = -1

    response = client.post("/predict", json=listing)

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "accommodates"]