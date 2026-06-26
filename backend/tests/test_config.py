import os
import unittest
from pathlib import Path

from app.config import get_settings


class ConfigTests(unittest.TestCase):
    def test_settings_loads_dotenv_from_current_working_directory(self) -> None:
        get_settings.cache_clear()
        env_path = Path(".env")
        old_env_file = env_path.read_text(encoding="utf-8") if env_path.exists() else None
        old_value = os.environ.pop("NVIDIA_API_KEY", None)

        try:
            env_path.write_text("NVIDIA_API_KEY=nvapi-test\n", encoding="utf-8")

            settings = get_settings()

            self.assertEqual(settings.ai_api_key, "nvapi-test")
        finally:
            get_settings.cache_clear()
            if old_value is not None:
                os.environ["NVIDIA_API_KEY"] = old_value
            if old_env_file is None:
                env_path.unlink(missing_ok=True)
            else:
                env_path.write_text(old_env_file, encoding="utf-8")

    def test_development_allows_local_angular_origins_by_default(self) -> None:
        get_settings.cache_clear()
        old_env = {key: os.environ.pop(key, None) for key in ["CORS_ORIGINS", "ENVIRONMENT"]}
        try:
            settings = get_settings()

            self.assertIn("http://localhost:4200", settings.cors_origin_list)
            self.assertIn("http://127.0.0.1:4200", settings.cors_origin_list)
        finally:
            get_settings.cache_clear()
            for key, value in old_env.items():
                if value is not None:
                    os.environ[key] = value

    def test_production_requires_explicit_cors_origins(self) -> None:
        get_settings.cache_clear()
        old_env = {key: os.environ.pop(key, None) for key in ["CORS_ORIGINS", "ENVIRONMENT"]}
        try:
            os.environ["ENVIRONMENT"] = "production"
            settings = get_settings()

            self.assertEqual(settings.cors_origin_list, [])
        finally:
            get_settings.cache_clear()
            for key, value in old_env.items():
                if value is not None:
                    os.environ[key] = value

if __name__ == "__main__":
    unittest.main()
