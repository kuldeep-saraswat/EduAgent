"""Request/response schemas for the chat API."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.config import ProviderName

MAX_MESSAGE_LENGTH = 4000


class ChatRequest(BaseModel):
    # hide_input_in_errors: keep user messages out of ValidationError text/tracebacks.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="User message to send to the LLM.",
        examples=["Explain Newton's second law in two sentences."],
    )
    provider: ProviderName | None = Field(
        default=None,
        description="LLM provider to use. Defaults to DEFAULT_LLM_PROVIDER.",
    )

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class ChatResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    response: str
    provider: str
    model: str
    latency_ms: float = Field(ge=0)
