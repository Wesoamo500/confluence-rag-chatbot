import os
import unittest
from contextlib import contextmanager
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app


@contextmanager
def isolated_empty_env_file():
    env_path = Path(".env")
    old_env_file = env_path.read_text(encoding="utf-8") if env_path.exists() else None
    managed_keys = [
        "AI_API_KEY",
        "NVIDIA_API_KEY",
        "AI_CHAPTER_API_KEY",
        "AI_BASE_URL",
        "NVIDIA_BASE_URL",
        "AI_CHAPTER_ENDPOINT",
        "CONFLUENCE_URL",
        "CONFLUENCE_USERNAME",
        "CONFLUENCE_API_TOKEN",
    ]
    old_env = {key: os.environ.pop(key, None) for key in managed_keys}
    try:
        if env_path.exists():
            env_path.unlink()
        get_settings.cache_clear()
        yield
    finally:
        get_settings.cache_clear()
        for key, value in old_env.items():
            if value is not None:
                os.environ[key] = value
        if old_env_file is not None:
            env_path.write_text(old_env_file, encoding="utf-8")


class HealthApiTests(unittest.TestCase):
    def test_development_cors_preflight_allows_angular_origin(self) -> None:
        with isolated_empty_env_file():
            app = create_app()

            with TestClient(app) as client:
                response = client.options(
                    "/api/chat",
                    headers={
                        "Origin": "http://localhost:4200",
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type",
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:4200")
    def test_health_endpoint_starts_without_external_service_credentials(self) -> None:
        with isolated_empty_env_file():
            app = create_app()

            with TestClient(app) as client:
                response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_ingest_endpoint_reports_configuration_reason_when_unavailable(self) -> None:
        with isolated_empty_env_file():
            app = create_app()

            with TestClient(app) as client:
                response = client.post("/api/ingest/space", json={"space_key": "ENG"})

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"]["error_code"], "INGESTION_NOT_CONFIGURED")


if __name__ == "__main__":
    unittest.main()
