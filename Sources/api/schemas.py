"""HTTP request validation; no model/config/history fields accepted from clients."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class ConversationCreate(RequestBody):
    title: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("title", mode="before")
    @classmethod
    def clean_title(cls, value):
        return " ".join(value.split()) if isinstance(value, str) else value


class ConversationRename(ConversationCreate):
    title: str = Field(min_length=1, max_length=100)


class RunCreate(RequestBody):
    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content", mode="before")
    @classmethod
    def trim_content(cls, value):
        return value.strip() if isinstance(value, str) else value


class ExecuteBody(RequestBody):
    pass


class ErrorDetail(BaseModel):
    code: str
    message: str
    retryable: bool
    details: dict


class ErrorEnvelope(BaseModel):
    error: ErrorDetail
    request_id: str


ERROR_RESPONSES = {status: {"model": ErrorEnvelope} for status in (400, 404, 405, 406, 409, 410, 413, 422, 429, 500, 503)}
