"""Initial TrafficRAG schema. Frozen DDL; never import application metadata here."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261115_0001"
down_revision = None
branch_labels = None
depends_on = None

def upgrade():
    # Frozen initial DDL, generated from the reviewed schema.
    op.create_table('users',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_users')),
    schema='trafficrag'
    )
    op.create_table('conversations',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('owner_id', sa.UUID(), nullable=False),
    sa.Column('title', sa.String(length=100), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('char_length(btrim(title)) BETWEEN 1 AND 100', name=op.f('ck_conversations_title_length')),
    sa.ForeignKeyConstraint(['owner_id'], ['trafficrag.users.id'], name=op.f('fk_conversations_owner_id_users'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_conversations')),
    sa.UniqueConstraint('id', 'owner_id', name='uq_conversations_id_owner'),
    schema='trafficrag'
    )
    op.create_index('ix_conversations_owner_page', 'conversations', ['owner_id', sa.literal_column('updated_at DESC'), sa.literal_column('id DESC')], unique=False, schema='trafficrag')
    op.create_table('messages',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('conversation_id', sa.UUID(), nullable=False),
    sa.Column('role', sa.String(length=16), nullable=False),
    sa.Column('content', sa.Text(), nullable=True),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('answer_status', sa.String(length=32), nullable=True),
    sa.Column('run_id', sa.UUID(), nullable=True),
    sa.Column('in_reply_to_message_id', sa.UUID(), nullable=True),
    sa.Column('supersedes_message_id', sa.UUID(), nullable=True),
    sa.Column('parent_message_id', sa.UUID(), nullable=True),
    sa.Column('version', sa.Integer(), server_default='1', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("answer_status IS NULL OR answer_status IN ('answered','insufficient_evidence','clarification_required')", name=op.f('ck_messages_answer_status')),
    sa.CheckConstraint("role <> 'assistant' OR status <> 'completed' OR (content IS NOT NULL AND char_length(btrim(content)) > 0 AND answer_status IS NOT NULL)", name=op.f('ck_messages_completed_answer')),
    sa.CheckConstraint("role <> 'user' OR (content IS NOT NULL AND char_length(btrim(content)) BETWEEN 1 AND 4000 AND answer_status IS NULL)", name=op.f('ck_messages_user_content')),
    sa.CheckConstraint("role IN ('user','assistant')", name=op.f('ck_messages_role')),
    sa.CheckConstraint("status IN ('accepted','queued','running','completed','failed','cancelled')", name=op.f('ck_messages_status')),
    sa.CheckConstraint('version > 0', name=op.f('ck_messages_version')),
    sa.ForeignKeyConstraint(['conversation_id'], ['trafficrag.conversations.id'], name=op.f('fk_messages_conversation_id_conversations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['in_reply_to_message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_messages_reply_same_conversation', initially='DEFERRED', deferrable=True),
    sa.ForeignKeyConstraint(['parent_message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_messages_parent_same_conversation', initially='DEFERRED', deferrable=True),
    sa.ForeignKeyConstraint(['supersedes_message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_messages_supersedes_same_conversation', initially='DEFERRED', deferrable=True),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_messages')),
    sa.UniqueConstraint('id', 'conversation_id', name='uq_messages_id_conversation'),
    schema='trafficrag'
    )
    op.create_index('ix_messages_conversation_page', 'messages', ['conversation_id', 'created_at', 'id'], unique=False, schema='trafficrag')
    op.create_table('feedback',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('owner_id', sa.UUID(), nullable=False),
    sa.Column('conversation_id', sa.UUID(), nullable=False),
    sa.Column('message_id', sa.UUID(), nullable=False),
    sa.Column('rating', sa.String(length=16), nullable=False),
    sa.Column('reason', sa.String(length=64), nullable=True),
    sa.Column('note', sa.String(length=1000), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("rating IN ('helpful','not_helpful')", name=op.f('ck_feedback_rating')),
    sa.ForeignKeyConstraint(['conversation_id', 'owner_id'], ['trafficrag.conversations.id', 'trafficrag.conversations.owner_id'], name=op.f('fk_feedback_conversation_id_conversations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_feedback_message_same_conversation', initially='DEFERRED', deferrable=True),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_feedback')),
    sa.UniqueConstraint('owner_id', 'message_id', name='uq_feedback_owner_message'),
    schema='trafficrag'
    )
    op.create_table('message_sources',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('conversation_id', sa.UUID(), nullable=False),
    sa.Column('message_id', sa.UUID(), nullable=False),
    sa.Column('source_id', sa.String(length=32), nullable=False),
    sa.Column('source_type', sa.String(length=16), nullable=False),
    sa.Column('title', sa.Text(), nullable=True),
    sa.Column('url', sa.Text(), nullable=True),
    sa.Column('domain', sa.Text(), nullable=True),
    sa.Column('document_id', sa.Text(), nullable=True),
    sa.Column('legal_locator', sa.Text(), nullable=True),
    sa.Column('effective_date', sa.Date(), nullable=True),
    sa.Column('snapshot', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("source_id ~ '^S[1-9][0-9]*$'", name=op.f('ck_message_sources_source_id')),
    sa.CheckConstraint("source_type IN ('internal','web')", name=op.f('ck_message_sources_source_type')),
    sa.ForeignKeyConstraint(['conversation_id'], ['trafficrag.conversations.id'], name=op.f('fk_message_sources_conversation_id_conversations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_sources_message_same_conversation', initially='DEFERRED', deferrable=True),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_message_sources')),
    sa.UniqueConstraint('message_id', 'source_id', name='uq_sources_message_source'),
    schema='trafficrag'
    )
    op.create_table('runs',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('conversation_id', sa.UUID(), nullable=False),
    sa.Column('owner_id', sa.UUID(), nullable=False),
    sa.Column('user_message_id', sa.UUID(), nullable=False),
    sa.Column('assistant_message_id', sa.UUID(), nullable=False),
    sa.Column('retry_of_run_id', sa.UUID(), nullable=True),
    sa.Column('status', sa.String(length=16), nullable=False),
    sa.Column('answer_status', sa.String(length=32), nullable=True),
    sa.Column('stop_reason', sa.String(length=64), nullable=True),
    sa.Column('error_code', sa.String(length=64), nullable=True),
    sa.Column('error_retryable', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('execution_mode', sa.String(length=16), server_default='direct', nullable=False),
    sa.Column('provider', sa.String(length=32), nullable=True),
    sa.Column('model', sa.String(length=128), nullable=True),
    sa.Column('config_version', sa.String(length=128), nullable=True),
    sa.Column('prompt_version', sa.String(length=128), nullable=True),
    sa.Column('corpus_version', sa.String(length=128), nullable=True),
    sa.Column('config_snapshot', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('progress', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('cancel_requested_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('queue_time_ms', sa.Float(), nullable=True),
    sa.Column('processing_time_ms', sa.Float(), nullable=True),
    sa.Column('total_latency_ms', sa.Float(), nullable=True),
    sa.CheckConstraint("(status IN ('queued','running') AND finished_at IS NULL) OR (status IN ('completed','failed','cancelled') AND finished_at IS NOT NULL)", name=op.f('ck_runs_terminal_time')),
    sa.CheckConstraint("answer_status IS NULL OR answer_status IN ('answered','insufficient_evidence','clarification_required')", name=op.f('ck_runs_answer_status')),
    sa.CheckConstraint("execution_mode IN ('direct','cloud_tasks')", name=op.f('ck_runs_execution_mode')),
    sa.CheckConstraint("status <> 'completed' OR (answer_status IS NOT NULL AND error_code IS NULL)", name=op.f('ck_runs_completed_result')),
    sa.CheckConstraint("status <> 'failed' OR error_code IS NOT NULL", name=op.f('ck_runs_failed_error')),
    sa.CheckConstraint("status <> 'running' OR started_at IS NOT NULL", name=op.f('ck_runs_running_time')),
    sa.CheckConstraint("status IN ('queued','running','completed','failed','cancelled')", name=op.f('ck_runs_status')),
    sa.CheckConstraint('(queue_time_ms IS NULL OR queue_time_ms >= 0) AND (processing_time_ms IS NULL OR processing_time_ms >= 0) AND (total_latency_ms IS NULL OR total_latency_ms >= 0)', name=op.f('ck_runs_nonnegative_latency')),
    sa.CheckConstraint('(started_at IS NULL OR started_at >= created_at) AND (finished_at IS NULL OR finished_at >= created_at)', name=op.f('ck_runs_time_order')),
    sa.CheckConstraint('user_message_id <> assistant_message_id', name=op.f('ck_runs_distinct_messages')),
    sa.ForeignKeyConstraint(['assistant_message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_runs_assistant_message_same_conversation', initially='DEFERRED', deferrable=True),
    sa.ForeignKeyConstraint(['conversation_id', 'owner_id'], ['trafficrag.conversations.id', 'trafficrag.conversations.owner_id'], name=op.f('fk_runs_conversation_id_conversations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['retry_of_run_id', 'conversation_id'], ['trafficrag.runs.id', 'trafficrag.runs.conversation_id'], name='fk_runs_retry_same_conversation', initially='DEFERRED', deferrable=True),
    sa.ForeignKeyConstraint(['user_message_id', 'conversation_id'], ['trafficrag.messages.id', 'trafficrag.messages.conversation_id'], name='fk_runs_user_message_same_conversation', initially='DEFERRED', deferrable=True),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_runs')),
    sa.UniqueConstraint('assistant_message_id', name='uq_runs_assistant_message'),
    sa.UniqueConstraint('id', 'conversation_id', name='uq_runs_id_conversation'),
    schema='trafficrag'
    )
    op.create_index('ix_runs_queue', 'runs', ['status', 'created_at', 'id'], unique=False, schema='trafficrag')
    op.create_index('uq_runs_active_conversation', 'runs', ['conversation_id'], unique=True, schema='trafficrag', postgresql_where=sa.text("status IN ('queued','running')"))
    op.create_index('uq_runs_active_owner', 'runs', ['owner_id'], unique=True, schema='trafficrag', postgresql_where=sa.text("status IN ('queued','running')"))
    op.create_table('idempotency_keys',
    sa.Column('owner_id', sa.UUID(), nullable=False),
    sa.Column('conversation_id', sa.UUID(), nullable=False),
    sa.Column('operation', sa.String(length=32), nullable=False),
    sa.Column('key', sa.UUID(), nullable=False),
    sa.Column('request_hash', sa.String(length=64), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("request_hash ~ '^[0-9a-f]{64}$'", name=op.f('ck_idempotency_keys_request_hash')),
    sa.ForeignKeyConstraint(['conversation_id', 'owner_id'], ['trafficrag.conversations.id', 'trafficrag.conversations.owner_id'], name=op.f('fk_idempotency_keys_conversation_id_conversations'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['run_id', 'conversation_id'], ['trafficrag.runs.id', 'trafficrag.runs.conversation_id'], name=op.f('fk_idempotency_keys_run_id_runs'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('owner_id', 'conversation_id', 'operation', 'key', name=op.f('pk_idempotency_keys')),
    schema='trafficrag'
    )
    op.create_table('run_events',
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('event_id', sa.BigInteger(), nullable=False),
    sa.Column('event_type', sa.String(length=64), nullable=False),
    sa.Column('schema_version', sa.Integer(), server_default='1', nullable=False),
    sa.Column('data', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('occurred_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('event_id > 0 AND schema_version > 0', name=op.f('ck_run_events_positive_sequence')),
    sa.ForeignKeyConstraint(['run_id'], ['trafficrag.runs.id'], name=op.f('fk_run_events_run_id_runs'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('run_id', 'event_id', name=op.f('pk_run_events')),
    schema='trafficrag'
    )
    op.create_table('usage_records',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=True),
    sa.Column('operation', sa.String(length=32), nullable=False),
    sa.Column('provider', sa.String(length=32), nullable=False),
    sa.Column('model', sa.String(length=128), nullable=True),
    sa.Column('input_tokens', sa.BigInteger(), nullable=True),
    sa.Column('output_tokens', sa.BigInteger(), nullable=True),
    sa.Column('estimated_cost_usd', sa.Numeric(precision=14, scale=8), nullable=True),
    sa.Column('measurement', sa.String(length=16), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("measurement IN ('reported','estimated','unknown')", name=op.f('ck_usage_records_measurement')),
    sa.CheckConstraint('(input_tokens IS NULL OR input_tokens >= 0) AND (output_tokens IS NULL OR output_tokens >= 0) AND (estimated_cost_usd IS NULL OR estimated_cost_usd >= 0)', name=op.f('ck_usage_records_nonnegative_usage')),
    sa.ForeignKeyConstraint(['run_id'], ['trafficrag.runs.id'], name=op.f('fk_usage_records_run_id_runs'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_usage_records')),
    schema='trafficrag'
    )
    op.create_index('ix_usage_records_created_at', 'usage_records', ['created_at'], unique=False, schema='trafficrag')
    op.create_index('ix_usage_records_run_id', 'usage_records', ['run_id'], unique=False, schema='trafficrag')
    op.create_foreign_key('fk_messages_run_same_conversation', 'messages', 'runs', ['run_id', 'conversation_id'], ['id', 'conversation_id'], source_schema='trafficrag', referent_schema='trafficrag', initially='DEFERRED', deferrable=True, use_alter=True)
    # ### end Alembic commands ###
    # Backend-only schema: deny table access to unprivileged API roles by default.
    for table in ('users', 'conversations', 'messages', 'runs', 'message_sources',
                  'run_events', 'feedback', 'usage_records', 'idempotency_keys'):
        op.execute(sa.text(f'ALTER TABLE trafficrag.{table} ENABLE ROW LEVEL SECURITY'))


def downgrade():
    # Frozen initial DDL, generated from the reviewed schema.
    op.drop_constraint('fk_messages_run_same_conversation', 'messages', schema='trafficrag', type_='foreignkey')
    op.drop_table('usage_records', schema='trafficrag')
    op.drop_table('run_events', schema='trafficrag')
    op.drop_table('idempotency_keys', schema='trafficrag')
    op.drop_table('runs', schema='trafficrag')
    op.drop_table('message_sources', schema='trafficrag')
    op.drop_table('feedback', schema='trafficrag')
    op.drop_table('messages', schema='trafficrag')
    op.drop_table('conversations', schema='trafficrag')
    op.drop_table('users', schema='trafficrag')
    # ### end Alembic commands ###
