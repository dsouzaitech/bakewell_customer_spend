"""
tests/test_api.py
=================
Integration tests for the FastAPI HTTP layer.

Uses the ``client`` fixture from ``conftest.py`` which wires the in-memory
SQLite DB into FastAPI's dependency injection system via ``get_db``.

Note: no Production model is registered in these tests (no live MLflow
Registry / trained model), so the model-info and prediction endpoints are
expected to respond in "degraded mode" (503) — this is documented,
intentional behaviour (see ``src/api/main.py`` lifespan and
``PROJECT_RULES.md`` §4, "Degraded mode is valid"). The ``GET /customers``
endpoint queries the raw ``customer_features`` table with MySQL-specific SQL
(``DATE_FORMAT``) and is not exercised here since it requires a live MySQL
instance seeded via ``database/schema.sql`` — it is covered by manual /
integration testing against a real database instead.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestRootEndpoint:

    def test_root_returns_200(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200

    def test_root_response_has_expected_keys(self, client: TestClient) -> None:
        response = client.get("/")
        data = response.json()
        for key in ("name", "version", "status", "docs"):
            assert key in data, f"Missing key: {key}"


class TestHealthEndpoint:

    def test_health_returns_200(self, client: TestClient) -> None:
        response = client.get("/health")
        # May return 200 "ok" or 200 "degraded" depending on component status.
        assert response.status_code == 200

    def test_health_response_has_expected_keys(self, client: TestClient) -> None:
        response = client.get("/health")
        data = response.json()
        for key in ("status", "components", "timestamp"):
            assert key in data, f"Missing key: {key}"

    def test_health_reports_database_component(self, client: TestClient) -> None:
        # The health check hits the real engine from app.state (built from
        # Hydra config, i.e. a live MySQL connection) rather than the
        # in-memory SQLite test session, so "ok" requires MySQL to be
        # reachable. Here we only assert the component is reported.
        response = client.get("/health")
        data = response.json()
        assert "database" in data["components"]
        assert data["components"]["database"]["status"] in ("ok", "error")

    def test_health_reports_degraded_without_production_model(
        self, client: TestClient
    ) -> None:
        # No Production model is registered in the test environment, so the
        # API must start in degraded mode rather than fail startup.
        response = client.get("/health")
        data = response.json()
        assert data["components"]["model"]["status"] == "error"
        assert data["status"] == "degraded"


class TestModelEndpointsDegradedMode:
    """
    With no Production model loaded, model-info endpoints must return 503
    rather than raising an unhandled error (see ``get_loaded_model`` in
    ``src/api/dependencies.py``).
    """

    def test_model_info_returns_503_without_production_model(
        self, client: TestClient
    ) -> None:
        response = client.get("/model/info")
        assert response.status_code == 503

    def test_model_version_returns_503_without_production_model(
        self, client: TestClient
    ) -> None:
        response = client.get("/model/version")
        assert response.status_code == 503


class TestPredictEndpointsDegradedMode:
    """
    With no Production model loaded, prediction endpoints must return 503
    rather than raising an unhandled error.
    """

    def test_predict_returns_503_without_production_model(
        self, client: TestClient
    ) -> None:
        response = client.post("/predict", json={"customer_id": 1})
        assert response.status_code == 503

    def test_batch_predict_returns_503_without_production_model(
        self, client: TestClient
    ) -> None:
        response = client.post("/batch_predict", json={"customer_ids": [1, 2, 3]})
        assert response.status_code == 503

    def test_predict_request_rejects_non_positive_customer_id(self) -> None:
        # Exercised at the Pydantic model level: in degraded mode (no
        # Production model loaded), the 503 from get_pipeline's dependency
        # chain pre-empts body validation at the HTTP layer, so the
        # validation rule itself is asserted directly here instead.
        import pytest
        from pydantic import ValidationError

        from src.api.models.requests import PredictRequest

        with pytest.raises(ValidationError):
            PredictRequest(customer_id=0)
