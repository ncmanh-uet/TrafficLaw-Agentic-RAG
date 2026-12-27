"""Migration scope is trafficrag only; never compare Supabase auth/storage schemas."""

from alembic import context
from Sources.infrastructure.database.tables import metadata, SCHEMA


def include_name(name, type_, parent_names):
    if type_ == "schema":
        return name == SCHEMA
    return True


connection = context.config.attributes.get("connection")
if connection is None:
    raise RuntimeError("Use python -m Sources.infrastructure.database.migrate with an explicit environment file")

context.configure(
    connection=connection, target_metadata=metadata, include_schemas=True,
    include_name=include_name, version_table_schema=SCHEMA,
    compare_type=True, compare_server_default=True,
)
with context.begin_transaction():
    context.run_migrations()
