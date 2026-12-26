"""Local configuration check, not a web server or an agent invocation."""

from __future__ import annotations

import argparse
import json
import sys

from pydantic import ValidationError
from pydantic_settings import SettingsError

from .settings import ConfigurationError, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TrafficRAG application configuration (no network/model calls)")
    parser.add_argument("--env-file", help="Explicit dotenv path; omit to use process environment only")
    parser.add_argument("--check", choices=("agent", "database", "auth", "dispatcher"),
                        action="append", default=[], help="Check a service's required inputs (repeatable)")
    args = parser.parse_args()
    try:
        settings = load_settings(env_file=args.env_file)
        for component in args.check:
            settings.validate_for(component)
    except ValidationError as exc:
        # Even structured Pydantic errors can include secret input values/context.
        fields = sorted({".".join(str(item) for item in err["loc"]) or "settings"
                         for err in exc.errors(include_input=False, include_context=False)})
        print("Invalid configuration fields: " + ", ".join(fields), file=sys.stderr)
        return 2
    except SettingsError:
        print("Unable to parse configuration; check field formats (for example JSON origins).", file=sys.stderr)
        return 2
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps({"status": "valid", "app_env": settings.app_env,
                      "execution_mode": settings.execution_mode,
                      "max_active_runs": settings.max_active_runs,
                      "checked_components": args.check}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
