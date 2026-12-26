"""Configuration boundaries: no services, actual credentials or model calls."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from Sources.application.__main__ import main
from Sources.application.settings import ConfigurationError, Settings, load_settings

PROCESS_BOOT_ENV = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH")
                    if name in os.environ}


class ApplicationSettingsTests(unittest.TestCase):
    def setUp(self):
        self.env_patch = patch.dict(os.environ, PROCESS_BOOT_ENV, clear=True)
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_packages_import_without_loading_models_or_opening_sockets(self):
        code = (
            "import sys\nfrom unittest.mock import patch\n"
            "with patch('socket.socket.connect', side_effect=AssertionError('Network not allowed')):\n"
            " import Sources.api, Sources.application\n"
            " from Sources.application.settings import load_settings\n"
            " assert load_settings().max_active_runs == 5\n"
            " assert 'sentence_transformers' not in sys.modules\n"
            " assert 'Sources.rag_core.retriever' not in sys.modules\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parents[2], timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_loading_is_explicit_and_does_not_mutate_environment(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("APP_ENV=test\nANTHROPIC_API_KEY=fixture-secret\nBATCH_UPSERT=10\n", encoding="utf-8")
            self.assertEqual(load_settings().app_env, "development")
            settings = load_settings(env_file=env_file)
            self.assertEqual(settings.app_env, "test")
            self.assertEqual(settings.anthropic_api_key.get_secret_value(), "fixture-secret")
            self.assertNotIn("ANTHROPIC_API_KEY", os.environ)

    def test_environment_overrides_dotenv_and_collection_alias_is_supported(self):
        with TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("APP_ENV=development\nCOLLECTION_NAME=legacy\n", encoding="utf-8")
            self.assertEqual(load_settings(env_file=env_file).qdrant_collection, "legacy")
            with patch.dict(os.environ, {"APP_ENV": "production", "QDRANT_COLLECTION": "deployed"}):
                settings = load_settings(env_file=env_file)
                self.assertEqual(settings.app_env, "production")
                self.assertEqual(settings.qdrant_collection, "deployed")

    def test_four_environment_names_and_bad_environment(self):
        for environment in ("development", "test", "staging", "production"):
            self.assertEqual(Settings(app_env=environment).app_env, environment)
        with self.assertRaises(ValidationError):
            Settings(app_env="unexpected")

    def test_service_requirements_are_deferred_and_provider_specific(self):
        settings = Settings(generator_provider="anthropic", generator_model=None)
        with self.assertRaisesRegex(ConfigurationError, "ANTHROPIC_API_KEY, GENERATOR_MODEL"):
            settings.validate_for("agent")
        self.assertEqual(Settings().generator_model, "claude-haiku-5-5")
        configured = Settings(generator_provider="anthropic", generator_model="fixture-model",
                              anthropic_api_key="fixture-secret")
        configured.validate_for("agent")
        with self.assertRaisesRegex(ConfigurationError, "DATABASE_URL"):
            configured.validate_for("database")
        with self.assertRaisesRegex(ConfigurationError, "SUPABASE_URL"):
            configured.validate_for("auth")

    def test_blank_optional_values_are_unconfigured(self):
        settings = Settings(anthropic_api_key="  ", database_url="", generator_model=" ",
                            generator_reasoning_effort="")
        self.assertIsNone(settings.anthropic_api_key)
        self.assertIsNone(settings.database_url)
        self.assertIsNone(settings.generator_model)
        self.assertIsNone(settings.generator_reasoning_effort)

    def test_direct_dispatch_does_not_require_cloud_tasks_inputs(self):
        Settings().validate_for("dispatcher")
        with self.assertRaisesRegex(ConfigurationError, "CLOUD_TASKS_PROJECT"):
            Settings(execution_mode="cloud_tasks").validate_for("dispatcher")
        Settings(execution_mode="cloud_tasks", cloud_tasks_project="fixture-project",
                 cloud_tasks_location="fixture-region", cloud_tasks_queue="fixture-queue",
                 cloud_tasks_worker_audience="https://worker.example.test",
                 cloud_tasks_service_account_email="worker@example.test").validate_for("dispatcher")

    def test_secret_values_are_masked_in_repr_and_serialized_settings(self):
        secret = "fixture-sensitive-value"
        settings = Settings(anthropic_api_key=secret, database_url=secret, qdrant_api_key=secret)
        self.assertNotIn(secret, repr(settings))
        self.assertNotIn(secret, settings.model_dump_json())

    def test_cors_requires_explicit_origins(self):
        with patch.dict(os.environ, {"CORS_ALLOW_ORIGINS": '["https://demo.example.test"]'}):
            self.assertEqual(load_settings().cors_allow_origins, ("https://demo.example.test",))
        for origin in ("*", "https://demo.example.test/path", "https://user:pass@example.test", "https://example.test:99999"):
            with self.subTest(origin=origin), self.assertRaises(ValidationError):
                Settings(cors_allow_origins=(origin,))

    def test_lease_and_concurrency_bounds(self):
        with self.assertRaises(ValidationError):
            Settings(lease_timeout_seconds=10, lease_heartbeat_seconds=10)
        with self.assertRaises(ValidationError):
            Settings(max_active_runs=6)
        with self.assertRaises(ValidationError):
            Settings(max_active_runs_per_user=2)

    def test_missing_explicit_file_has_safe_error(self):
        with self.assertRaisesRegex(ConfigurationError, "does not exist"):
            load_settings(env_file="missing-secret-looking-file.env")

    def test_cli_invalid_field_does_not_echo_input(self):
        with patch.dict(os.environ, {"API_PORT": "fixture-sensitive-input"}), \
                patch.object(sys, "argv", ["config-check"]), redirect_stderr(StringIO()) as stderr:
            self.assertEqual(main(), 2)
            self.assertIn("api_port", stderr.getvalue())
            self.assertNotIn("fixture-sensitive-input", stderr.getvalue())

    def test_cli_bad_json_cors_is_sanitized(self):
        with patch.dict(os.environ, {"CORS_ALLOW_ORIGINS": "fixture-sensitive-input"}), \
                patch.object(sys, "argv", ["config-check"]), redirect_stderr(StringIO()) as stderr:
            self.assertEqual(main(), 2)
            self.assertNotIn("fixture-sensitive-input", stderr.getvalue())

    def test_cli_success_prints_only_allowlisted_summary(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-sensitive-value"}), \
                patch.object(sys, "argv", ["config-check"]), redirect_stdout(StringIO()) as stdout:
            self.assertEqual(main(), 0)
            self.assertIn('"status": "valid"', stdout.getvalue())
            self.assertNotIn("fixture-sensitive-value", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
