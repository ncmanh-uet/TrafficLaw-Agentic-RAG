"""SQLAlchemy Core schema. No create_all(), database I/O or Auth internals."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

SCHEMA = "trafficrag"
metadata = sa.MetaData(schema=SCHEMA, naming_convention={
    "ix": "ix_%(table_name)s_%(column_0_name)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
})


def uid(name="id", **kwargs):
    return sa.Column(name, UUID(as_uuid=True), **kwargs)


def timestamp(name, nullable=False):
    return sa.Column(name, sa.DateTime(timezone=True), nullable=nullable,
                     server_default=None if nullable else sa.func.now())


def conversation_fk(*, owner=False):
    local = ["conversation_id", "owner_id"] if owner else ["conversation_id"]
    remote = [f"{SCHEMA}.conversations.id", f"{SCHEMA}.conversations.owner_id"] if owner else [f"{SCHEMA}.conversations.id"]
    return sa.ForeignKeyConstraint(local, remote, ondelete="CASCADE")


def message_fk(column, name):
    return sa.ForeignKeyConstraint(
        [column, "conversation_id"], [f"{SCHEMA}.messages.id", f"{SCHEMA}.messages.conversation_id"],
        name=name, deferrable=True, initially="DEFERRED",
    )


users = sa.Table("users", metadata,
    uid(primary_key=True), timestamp("created_at"),
)
conversations = sa.Table("conversations", metadata,
    uid(primary_key=True), uid("owner_id", nullable=False),
    sa.Column("auto_title", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.Column("title", sa.String(100), nullable=False),
    timestamp("created_at"), timestamp("updated_at"),
    sa.ForeignKeyConstraint(["owner_id"], [f"{SCHEMA}.users.id"], ondelete="CASCADE"),
    sa.UniqueConstraint("id", "owner_id", name="uq_conversations_id_owner"),
    sa.CheckConstraint("char_length(btrim(title)) BETWEEN 1 AND 100", name="title_length"),
)
sa.Index("ix_conversations_owner_page", conversations.c.owner_id, conversations.c.updated_at.desc(), conversations.c.id.desc())

messages = sa.Table("messages", metadata,
    uid(primary_key=True), uid("conversation_id", nullable=False),
    sa.Column("role", sa.String(16), nullable=False), sa.Column("content", sa.Text),
    sa.Column("status", sa.String(16), nullable=False), sa.Column("answer_status", sa.String(32)),
    uid("run_id"), uid("in_reply_to_message_id"), uid("supersedes_message_id"),
    uid("parent_message_id"), sa.Column("version", sa.Integer, nullable=False, server_default="1"),
    timestamp("created_at"), conversation_fk(),
    sa.UniqueConstraint("id", "conversation_id", name="uq_messages_id_conversation"),
    sa.CheckConstraint("role IN ('user','assistant')", name="role"),
    sa.CheckConstraint("status IN ('accepted','queued','running','completed','failed','cancelled')", name="status"),
    sa.CheckConstraint("answer_status IS NULL OR answer_status IN ('answered','insufficient_evidence','clarification_required')", name="answer_status"),
    sa.CheckConstraint("version > 0", name="version"),
    sa.CheckConstraint("role <> 'user' OR (content IS NOT NULL AND char_length(btrim(content)) BETWEEN 1 AND 4000 AND answer_status IS NULL)", name="user_content"),
    sa.CheckConstraint("role <> 'assistant' OR status <> 'completed' OR (content IS NOT NULL AND char_length(btrim(content)) > 0 AND answer_status IS NOT NULL)", name="completed_answer"),
    message_fk("in_reply_to_message_id", "fk_messages_reply_same_conversation"),
    message_fk("supersedes_message_id", "fk_messages_supersedes_same_conversation"),
    message_fk("parent_message_id", "fk_messages_parent_same_conversation"),
)
sa.Index("ix_messages_conversation_page", messages.c.conversation_id, messages.c.created_at, messages.c.id)

runs = sa.Table("runs", metadata,
    uid(primary_key=True), uid("conversation_id", nullable=False), uid("owner_id", nullable=False),
    uid("claim_token"),
    sa.Column("resolved_query", sa.Text),
    sa.Column("rewrite_version", sa.String(32)),
    uid("user_message_id", nullable=False), uid("assistant_message_id", nullable=False), uid("retry_of_run_id"),
    sa.Column("status", sa.String(16), nullable=False), sa.Column("answer_status", sa.String(32)),
    sa.Column("stop_reason", sa.String(64)), sa.Column("error_code", sa.String(64)),
    sa.Column("error_retryable", sa.Boolean, nullable=False, server_default=sa.false()),
    sa.Column("execution_mode", sa.String(16), nullable=False, server_default="direct"),
    sa.Column("provider", sa.String(32)), sa.Column("model", sa.String(128)),
    sa.Column("config_version", sa.String(128)), sa.Column("prompt_version", sa.String(128)),
    sa.Column("corpus_version", sa.String(128)),
    sa.Column("config_snapshot", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    sa.Column("progress", JSONB),
    sa.Column("purged_event_id", sa.BigInteger),
    timestamp("created_at"), timestamp("started_at", True), timestamp("finished_at", True),
    timestamp("cancel_requested_at", True),
    sa.Column("queue_time_ms", sa.Float), sa.Column("processing_time_ms", sa.Float), sa.Column("total_latency_ms", sa.Float),
    conversation_fk(owner=True),
    sa.UniqueConstraint("id", "conversation_id", name="uq_runs_id_conversation"),
    sa.UniqueConstraint("assistant_message_id", name="uq_runs_assistant_message"),
    message_fk("user_message_id", "fk_runs_user_message_same_conversation"),
    message_fk("assistant_message_id", "fk_runs_assistant_message_same_conversation"),
    sa.ForeignKeyConstraint(["retry_of_run_id", "conversation_id"], [f"{SCHEMA}.runs.id", f"{SCHEMA}.runs.conversation_id"], name="fk_runs_retry_same_conversation", deferrable=True, initially="DEFERRED"),
    sa.CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name="status"),
    sa.CheckConstraint("execution_mode IN ('direct','cloud_tasks')", name="execution_mode"),
    sa.CheckConstraint("answer_status IS NULL OR answer_status IN ('answered','insufficient_evidence','clarification_required')", name="answer_status"),
    sa.CheckConstraint("user_message_id <> assistant_message_id", name="distinct_messages"),
    sa.CheckConstraint("(status IN ('queued','running') AND finished_at IS NULL) OR (status IN ('completed','failed','cancelled') AND finished_at IS NOT NULL)", name="terminal_time"),
    sa.CheckConstraint("status <> 'running' OR started_at IS NOT NULL", name="running_time"),
    sa.CheckConstraint("status <> 'completed' OR (answer_status IS NOT NULL AND error_code IS NULL)", name="completed_result"),
    sa.CheckConstraint("status <> 'failed' OR error_code IS NOT NULL", name="failed_error"),
    sa.CheckConstraint("(started_at IS NULL OR started_at >= created_at) AND (finished_at IS NULL OR finished_at >= created_at)", name="time_order"),
    sa.CheckConstraint("(queue_time_ms IS NULL OR queue_time_ms >= 0) AND (processing_time_ms IS NULL OR processing_time_ms >= 0) AND (total_latency_ms IS NULL OR total_latency_ms >= 0)", name="nonnegative_latency"),
)
messages.append_constraint(sa.ForeignKeyConstraint(
    ["run_id", "conversation_id"], [f"{SCHEMA}.runs.id", f"{SCHEMA}.runs.conversation_id"],
    name="fk_messages_run_same_conversation", use_alter=True, deferrable=True, initially="DEFERRED",
))
active = sa.text("status IN ('queued','running')")
sa.Index("uq_runs_active_owner", runs.c.owner_id, unique=True, postgresql_where=active)
sa.Index("uq_runs_active_conversation", runs.c.conversation_id, unique=True, postgresql_where=active)
sa.Index("ix_runs_queue", runs.c.status, runs.c.created_at, runs.c.id)

message_sources = sa.Table("message_sources", metadata,
    uid(primary_key=True), uid("conversation_id", nullable=False), uid("message_id", nullable=False),
    sa.Column("source_id", sa.String(32), nullable=False), sa.Column("source_type", sa.String(16), nullable=False),
    sa.Column("title", sa.Text), sa.Column("url", sa.Text), sa.Column("domain", sa.Text),
    sa.Column("document_id", sa.Text), sa.Column("legal_locator", sa.Text), sa.Column("effective_date", sa.Date),
    sa.Column("snapshot", JSONB, nullable=False, server_default=sa.text("'{}'::jsonb")),
    timestamp("created_at"), conversation_fk(), message_fk("message_id", "fk_sources_message_same_conversation"),
    sa.UniqueConstraint("message_id", "source_id", name="uq_sources_message_source"),
    sa.CheckConstraint("source_type IN ('internal','web')", name="source_type"),
    sa.CheckConstraint("source_id ~ '^S[1-9][0-9]*$'", name="source_id"),
)
run_events = sa.Table("run_events", metadata,
    uid("run_id", nullable=False), sa.Column("event_id", sa.BigInteger, nullable=False),
    sa.Column("event_type", sa.String(64), nullable=False),
    sa.Column("schema_version", sa.Integer, nullable=False, server_default="1"),
    sa.Column("data", JSONB, nullable=False), timestamp("occurred_at"),
    sa.PrimaryKeyConstraint("run_id", "event_id"),
    sa.ForeignKeyConstraint(["run_id"], [f"{SCHEMA}.runs.id"], ondelete="CASCADE"),
    sa.CheckConstraint("event_id > 0 AND schema_version > 0", name="positive_sequence"),
)
feedback = sa.Table("feedback", metadata,
    uid(primary_key=True), uid("owner_id", nullable=False), uid("conversation_id", nullable=False), uid("message_id", nullable=False),
    sa.Column("rating", sa.String(16), nullable=False), sa.Column("reason", sa.String(64)), sa.Column("note", sa.String(1000)),
    timestamp("created_at"), timestamp("updated_at"), conversation_fk(owner=True),
    message_fk("message_id", "fk_feedback_message_same_conversation"),
    sa.UniqueConstraint("owner_id", "message_id", name="uq_feedback_owner_message"),
    sa.CheckConstraint("rating IN ('helpful','not_helpful')", name="rating"),
)
usage_records = sa.Table("usage_records", metadata,
    uid(primary_key=True), uid("run_id"),
    sa.Column("operation", sa.String(32), nullable=False),
    sa.Column("provider", sa.String(32), nullable=False), sa.Column("model", sa.String(128)),
    sa.Column("input_tokens", sa.BigInteger), sa.Column("output_tokens", sa.BigInteger),
    sa.Column("estimated_cost_usd", sa.Numeric(14, 8)),
    sa.Column("measurement", sa.String(16), nullable=False), timestamp("created_at"),
    sa.ForeignKeyConstraint(["run_id"], [f"{SCHEMA}.runs.id"], ondelete="SET NULL"),
    sa.CheckConstraint("measurement IN ('reported','estimated','unknown')", name="measurement"),
    sa.CheckConstraint("(input_tokens IS NULL OR input_tokens >= 0) AND (output_tokens IS NULL OR output_tokens >= 0) AND (estimated_cost_usd IS NULL OR estimated_cost_usd >= 0)", name="nonnegative_usage"),
)
sa.Index("ix_usage_records_created_at", usage_records.c.created_at)
sa.Index("ix_usage_records_run_id", usage_records.c.run_id)
idempotency_keys = sa.Table("idempotency_keys", metadata,
    uid("owner_id", nullable=False), uid("conversation_id", nullable=False),
    sa.Column("operation", sa.String(32), nullable=False), uid("key", nullable=False),
    sa.Column("request_hash", sa.String(64), nullable=False), uid("run_id", nullable=False), timestamp("created_at"),
    sa.PrimaryKeyConstraint("owner_id", "conversation_id", "operation", "key"), conversation_fk(owner=True),
    sa.ForeignKeyConstraint(["run_id", "conversation_id"], [f"{SCHEMA}.runs.id", f"{SCHEMA}.runs.conversation_id"], ondelete="CASCADE"),
    sa.CheckConstraint("request_hash ~ '^[0-9a-f]{64}$'", name="request_hash"),
)

# No run FK: physical work may outlive deletion of a chat.
execution_slots = sa.Table("execution_slots", metadata,
    sa.Column("slot_id", sa.SmallInteger, primary_key=True, autoincrement=False),
    sa.Column("run_id", sa.UUID, unique=True),
    sa.Column("claim_token", sa.UUID, unique=True),
    sa.Column("worker_id", sa.UUID),
    sa.Column("lease_until", sa.DateTime(timezone=True)),
    sa.CheckConstraint("slot_id BETWEEN 1 AND 5", name="slot_range"),
    sa.CheckConstraint("num_nonnulls(run_id, claim_token, worker_id, lease_until) IN (0, 4)", name="occupancy"),
)
