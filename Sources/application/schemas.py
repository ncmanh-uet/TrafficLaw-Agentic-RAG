"""Public service results; persistence supplies run/message IDs in later tasks."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AnswerStatus = Literal["answered", "insufficient_evidence", "clarification_required"]
StopCode = Literal["CLARIFICATION_REQUIRED", "SUCCESS", "INSUFFICIENT_EVIDENCE", "MAX_ITERATIONS", "MAX_TOOL_CALLS",
                   "TOOL_FAILURE", "INTERNAL_ERROR"]


class PublicModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Citation(PublicModel):
    source_id: str = Field(pattern=r"^S[1-9]\d*$")
    source_type: Literal["internal", "web"]
    title: str | None = None
    url: str | None = None
    domain: str | None = None
    document_id: str | None = None
    legal_locator: str | None = None
    effective_date: date | None = None


class ServiceError(PublicModel):
    code: Literal["TOOL_FAILURE", "AGENT_EXECUTION_FAILED", "INVALID_AGENT_RESULT"]
    message: str
    retryable: bool = False


class AgentResult(PublicModel):
    status: Literal["completed", "failed"]
    content: str | None = None
    answer_status: AnswerStatus | None = None
    sources: tuple[Citation, ...] = ()
    stop_reason: StopCode
    processing_time_ms: float = Field(ge=0, allow_inf_nan=False)
    error: ServiceError | None = None

    @model_validator(mode="after")
    def valid_terminal_shape(self) -> "AgentResult":
        if self.status == "completed":
            if not self.content or self.answer_status is None or self.error is not None:
                raise ValueError("Completed results require content and answer status, without error")
        elif self.error is None or self.content is not None or self.answer_status is not None or self.sources:
            raise ValueError("Failed results require an error and no answer or sources")
        return self
