"""Explicit engine ownership, bounded pooling and credential-safe failures."""

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.pool import NullPool

from Sources.application.settings import ConfigurationError, Settings


def build_database_engine(settings: Settings, *, migration: bool = False) -> Engine:
    """Construct without connecting. Call dispose() after all users have drained."""
    settings.validate_for("database")
    try:
        url = make_url(settings.database_url.get_secret_value())
        if (url.drivername != "postgresql+psycopg" or not url.host or not url.database
                or any(c in url.host for c in "/:@?#[]") or any(c.isspace() for c in url.host)):
            raise ValueError
        if url.query.get("sslmode") not in {"require", "verify-ca", "verify-full"}:
            raise ValueError
        if migration and url.port == 6543:
            raise ValueError
        options = {"poolclass": NullPool} if migration else {
            "pool_size": settings.database_pool_size, "max_overflow": 0,
            "pool_timeout": 10, "pool_pre_ping": True, "pool_recycle": 300,
        }
        return create_engine(
            url, echo=False, hide_parameters=True,
            connect_args={"connect_timeout": 10, "prepare_threshold": None,
                          "options": "-c timezone=UTC -c statement_timeout=30000 -c lock_timeout=10000"},
            **options,
        )
    except Exception:
        raise ConfigurationError(
            "DATABASE_URL requires postgresql+psycopg and SSL; migrations require direct/session connection"
        ) from None
