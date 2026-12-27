"""Transport-independent snapshots and repository execution claims."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from .schemas import AnswerStatus, Citation, PublicModel


@dataclass(frozen=True)
class Identity:
    user_id: str


class RunError(PublicModel):
    code: str
    message: str
    retryable: bool = False


class MessageSnapshot(PublicModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str | None = None
    created_at: datetime
    run_id: str | None = None
    in_reply_to_message_id: str | None = None
    status: Literal["accepted", "queued", "running", "completed", "failed", "cancelled"]
    answer_status: AnswerStatus | None = None
    sources: tuple[Citation, ...] = ()
    supersedes_message_id: str | None = None


class ConversationSnapshot(PublicModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    active_run_id: str | None = None


class ConversationPage(PublicModel):
    items: tuple[ConversationSnapshot, ...]
    next_cursor: str | None
    has_more: bool


class MessagePage(PublicModel):
    items: tuple[MessageSnapshot, ...]
    next_cursor: str | None
    has_more: bool


class RunSnapshot(PublicModel):
    id: str
    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    retry_of_run_id: str | None = None
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    answer_status: AnswerStatus | None = None
    stop_reason: str | None = None
    progress: dict[str, str] | None = None
    error: RunError | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    queue_time_ms: float | None = None
    processing_time_ms: float | None = None
    total_latency_ms: float | None = None
    latest_event_id: str | None = None
    execution_mode: Literal["direct", "cloud_tasks"] = "direct"
    events_url: str | None = None
    execute_url: str | None = None
    result: MessageSnapshot | None = None


@dataclass(frozen=True)
class RunEvent:
    event_id: int
    kind: str
    occurred_at: datetime
    data: dict
    schema_version: int = 1


@dataclass(frozen=True)
class EventPage:
    events: tuple[RunEvent, ...]
    terminal: bool


@dataclass(frozen=True)
class ExecutionClaim:
    run_id: str
    owner_id: str
    created_at: datetime
    token: str = field(repr=False)
    query: str = field(repr=False)
    history: tuple[tuple[str, str, str], ...] = field(default=(), repr=False)


class RunOperationError(Exception):
    """Application failure code with explicitly safe details, no HTTP coupling."""

    def __init__(self, code: str, details: dict[str, str | None] | None = None):
        self.code = code
        self.details = details or {}
        super().__init__(code)
