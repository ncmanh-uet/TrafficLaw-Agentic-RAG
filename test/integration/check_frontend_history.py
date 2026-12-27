"""Run the browser against an isolated user and a fake agent on the configured Supabase."""
import os
from pathlib import Path
import subprocess
from threading import Timer
from uuid import uuid4

import sqlalchemy as sa

from Sources.application.settings import load_settings
from Sources.infrastructure.database.connection import build_database_engine
from Sources.infrastructure.database.tables import users
from test.integration.check_history import server


def check():
    settings = load_settings(env_file=".env").model_copy(update={
        "app_env": "test", "execution_mode": "direct",
        "cors_allow_origins": ("http://localhost:5174",),
        "health_probe_timeout_seconds": 12,
    })
    owner = uuid4()
    engine = build_database_engine(settings, migration=True)
    try:
        with server(settings, [owner]) as (client, service, _):
            # Let the first slow call finish physically after cancellation.
            # The same query is then available for a successful retry.
            ask = service.ask

            def unblock_after_cancel(query):
                if not service.calls:
                    timer = Timer(15, service.release.set)
                    timer.daemon = True
                    timer.start()
                return ask(query)

            service.ask = unblock_after_cancel
            origin = str(client.base_url).split("/api/v1/")[0]
            env = dict(os.environ, P4_TEST_API=origin, VITE_API_BASE_URL=origin)
            frontend = Path(__file__).resolve().parents[2] / "frontend"
            subprocess.run(
                ["node", "node_modules/@playwright/test/cli.js", "test",
                 "supabase.spec.ts", "--project", "desktop", "--reporter=list"],
                cwd=frontend, env=env, timeout=180, check=True,
            )
            assert service.calls == 2
    finally:
        try:
            with engine.begin() as db:
                db.execute(users.delete().where(users.c.id == owner))
                assert not db.scalar(sa.select(users.c.id).where(users.c.id == owner))
        finally:
            engine.dispose()


if __name__ == "__main__":
    check()
