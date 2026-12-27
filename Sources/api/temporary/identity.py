"""TEMP P1-03: replace/delete at P5-01, not a JWT/auth fallback."""

from fastapi import Request

from Sources.application.run_models import Identity
from Sources.application.settings import ConfigurationError


def get_current_identity(request: Request) -> Identity:
    if request.app.state.settings.app_env not in {"development", "test"}:
        raise ConfigurationError("Development identity is not permitted in this environment")
    return Identity(user_id="991dd48a-e488-48ac-97aa-683d764f6b92")
