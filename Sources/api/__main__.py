"""Single-process local API with a bounded HTTP shutdown grace."""

import argparse
import sys

from pydantic import ValidationError
from pydantic_settings import SettingsError

from Sources.application.settings import ConfigurationError, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local TrafficRAG API (single process)")
    parser.add_argument("--env-file", help="Explicit dotenv path; omit for process environment only")
    args = parser.parse_args()
    try:
        settings = load_settings(env_file=args.env_file)
        from .app import create_app
        app = create_app(settings)
    except (ValidationError, SettingsError, ConfigurationError):
        print("Invalid API configuration or unsupported environment/execution mode.", file=sys.stderr)
        return 2
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, workers=1,
                timeout_graceful_shutdown=settings.shutdown_grace_seconds,
                log_level=settings.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
