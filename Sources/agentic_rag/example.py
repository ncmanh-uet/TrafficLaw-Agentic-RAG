"""Chatbot CLI using the same settings, factory and facade as the application."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from pydantic import ValidationError
from pydantic_settings import SettingsError

from Sources.application.agent_service import ResourceCleanupError
from Sources.application.factory import AgentInitializationError, build_agent_service
from Sources.application.settings import ConfigurationError, load_settings


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run one TrafficRAG chatbot query (Anthropic / Claude Haiku 5.5 by default)")
    parser.add_argument("query", help="Vietnamese traffic-law question")
    parser.add_argument("--env-file", help="Explicit dotenv path; omit to read process environment only")
    parser.add_argument("--debug", action="store_true", help="Include internal state; local debugging only")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(env_file=args.env_file)
        with build_agent_service(settings) as service:
            if args.debug:
                diagnostic = service.ask_debug(args.query)
                result = diagnostic.result
                output = {"result": result.model_dump(mode="json"), "state": diagnostic.state}
            else:
                result = service.ask(args.query)
                output = result.model_dump(mode="json")
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0 if result.status == "completed" else 1
    except (ValidationError, SettingsError):
        print("Invalid application configuration; check environment field formats.", file=sys.stderr)
    except (ConfigurationError, AgentInitializationError, ResourceCleanupError) as exc:
        print(str(exc), file=sys.stderr)
    except ValueError:
        print("Query must contain 1 to 4000 Unicode code points.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
