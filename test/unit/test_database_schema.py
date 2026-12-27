"""Offline migration compilation and connection boundary tests; no credentials."""

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from alembic.migration import MigrationContext
from alembic.operations import Operations
from pydantic import SecretStr
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable, CreateIndex

from Sources.application.settings import ConfigurationError, Settings
from Sources.infrastructure.database.connection import build_database_engine
from Sources.infrastructure.database.tables import metadata


class DatabaseSchemaTests(TestCase):
    def settings(self, url="postgresql+psycopg://fixture:fixture@localhost:5432/postgres?sslmode=require"):
        return Settings(_env_file=None, database_url=SecretStr(url))

    def test_engine_is_lazy_bounded_and_disposable(self):
        with patch("socket.socket.connect", side_effect=AssertionError("No network")):
            engine = build_database_engine(self.settings())
            self.assertEqual(engine.pool.size(), 5)
            self.assertTrue(engine.hide_parameters)
            self.assertFalse(engine.echo)
            engine.dispose()

    def test_unsafe_urls_fail_without_echoing_credentials(self):
        for url in (
            "postgresql+psycopg://fixture:DO_NOT_PRINT@localhost/postgres",
            "postgresql+psycopg://fixture:DO_NOT_PRINT@bad@localhost/postgres?sslmode=require",
            "sqlite:///DO_NOT_PRINT",
        ):
            with self.subTest(url_type=url.split(':')[0]):
                with self.assertRaises(ConfigurationError) as caught:
                    build_database_engine(self.settings(url))
                self.assertNotIn("DO_NOT_PRINT", str(caught.exception))

    def test_transaction_pooler_not_used_for_migrations(self):
        with self.assertRaises(ConfigurationError):
            build_database_engine(self.settings(
                "postgresql+psycopg://fixture:fixture@localhost:6543/postgres?sslmode=require"
            ), migration=True)

    def test_all_tables_and_indexes_compile_for_postgresql(self):
        self.assertEqual(len(metadata.tables), 10)
        for table in metadata.sorted_tables:
            self.assertIn("trafficrag", str(CreateTable(table).compile(dialect=postgresql.dialect())))
            for index in table.indexes:
                self.assertTrue(str(CreateIndex(index).compile(dialect=postgresql.dialect())))

    def test_frozen_migration_compiles_upgrade_and_downgrade_offline(self):
        path = Path(__file__).resolve().parents[2] / "migrations/versions/20261115_0001_initial.py"
        spec = spec_from_file_location("initial_migration", path)
        migration = module_from_spec(spec)
        spec.loader.exec_module(migration)
        output = StringIO()
        context = MigrationContext.configure(dialect_name="postgresql", opts={
            "as_sql": True, "output_buffer": output,
        })
        with Operations.context(context):
            migration.upgrade()
            migration.downgrade()
        sql = output.getvalue()
        self.assertEqual(sql.count("CREATE TABLE trafficrag."), 9)
        self.assertEqual(sql.count("DROP TABLE trafficrag."), 9)
        self.assertIn("fk_messages_run_same_conversation", sql)
        self.assertIn("uq_runs_active_owner", sql)
        self.assertIn("error_retryable BOOLEAN DEFAULT false", sql)
        self.assertEqual(sql.count("ENABLE ROW LEVEL SECURITY"), 9)
        self.assertNotIn("DROP SCHEMA", sql)

    def test_downgrade_is_gated_before_loading_credentials(self):
        from Sources.infrastructure.database.migrate import main
        with patch("Sources.infrastructure.database.migrate.load_settings") as load:
            with redirect_stdout(StringIO()), patch("sys.stderr", new=StringIO()):
                with self.assertRaises(SystemExit):
                    main(["downgrade"])
            load.assert_not_called()
