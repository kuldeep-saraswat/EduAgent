"""Provider-agnostic LLM interface, shared types and exceptions."""

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# Shared types
# --------------------------------------------------------------------------- #


class ChatMessage(BaseModel):
    """A single message in a conversation sent to an LLM."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMResponse(BaseModel):
    """Uniform result returned by every provider.

    ``content`` always holds the raw text. ``parsed`` is populated only when a
    schema was supplied to ``generate``.
    """

    content: str
    parsed: BaseModel | None = None
    provider: str
    model: str


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #


class LLMError(Exception):
    """Base class for all LLM-layer errors.

    ``message`` is written for API clients and never contains secrets.
    ``debug_detail`` carries the underlying cause (status codes, request IDs,
    upstream error text) for server-side logs only; it is never returned to clients.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        debug_detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.debug_detail = debug_detail


class UnsupportedProviderError(LLMError):
    """The requested provider name is not known."""


class ProviderConfigurationError(LLMError):
    """The provider cannot be used because it is missing or has invalid configuration."""


class ProviderUnavailableError(LLMError):
    """The provider could not be reached, or the model is not available."""


class ProviderTimeoutError(LLMError):
    """The provider did not respond in time."""


class ProviderResponseError(LLMError):
    """The provider returned an error or an unusable response."""


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #


class LLMProvider(ABC):
    """Common interface implemented by all LLM providers."""

    name: str

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        schema: type[BaseModel] | None = None,
    ) -> LLMResponse:
        """Generate a completion for ``messages``.

        If ``schema`` is given, the provider requests structured output and
        returns the validated instance in ``LLMResponse.parsed``.
        """

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier this provider will use."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook, default no-op
        """Release network resources held by the provider."""
