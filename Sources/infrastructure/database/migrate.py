"""Safe migration CLI: explicit dotenv, no credential-bearing traceback/logging."""

import argparse
import json
import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import text

from Sources.application.settings import load_settings
from .connection import build_database_engine

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "current", "upgrade", "verify", "downgrade"))
    parser.add_argument("--env-file")
    parser.add_argument("--allow-destructive", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "downgrade" and not args.allow_destructive:
        parser.error("downgrade destroys application data; requires --allow-destructive")
    # Driver exceptions may contain SQL/hosts. Do not configure SQL echo or dump settings.
    logging.getLogger("sqlalchemy.engine").setLevel(logging.CRITICAL)
    engine = None
    try:
        settings = load_settings(env_file=args.env_file)
        engine = build_database_engine(settings, migration=True)
        with engine.begin() as connection:
            connection.execute(text("SELECT 1"))
            if args.action == "check":
                # pg_stat_ssl describes the pooler-to-Postgres hop, not our TLS connection.
                print(json.dumps({"connection": "ok", "client_tls": bool(
                    connection.connection.driver_connection.pgconn.ssl_in_use)}))
                return 0
            config = Config(str(ROOT / "alembic.ini"))
            config.attributes["connection"] = connection
            if args.action in {"upgrade", "downgrade"}:
                # Session-scoped advisory lock is avoided; transaction lock releases on commit.
                connection.execute(text("SELECT pg_advisory_xact_lock(84201501)"))
            if args.action == "upgrade":
                connection.execute(text("CREATE SCHEMA IF NOT EXISTS trafficrag"))
                connection.execute(text("REVOKE ALL ON SCHEMA trafficrag FROM PUBLIC"))
                command.upgrade(config, "head")
                print('{"migration": "upgraded_to_head"}')
            elif args.action == "downgrade":
                command.downgrade(config, "base")
                print('{"migration": "downgraded_to_base"}')
            elif args.action == "verify":
                command.check(config)
                print('{"schema": "matches_metadata"}')
            else:
                command.current(config, check_heads=True)
        return 0
    except Exception as exc:
        original = getattr(exc, "orig", exc)
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "sqlstate": getattr(original, "sqlstate", None),
                          "message": "Database operation failed; credentials and raw database errors suppressed."}))
        return 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
