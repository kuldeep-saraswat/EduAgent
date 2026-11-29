"""Stage 3: embedding providers. No network; fastembed integration is opt-in."""

import math
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from app.services.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingResponseError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    create_embedding_provider,
)
from app.services.embeddings.base import check_vectors
from app.services.embeddings.fastembed_provider import FastEmbedProvider
from app.services.embeddings.openai_provider import OpenAIEmbeddingProvider
from tests.conftest import make_settings
from tests.fakes import FakeEmbeddingProvider

_REQ = httpx.Request("POST", "https://api.openai.com/v1/embeddings")


def _openai(create: AsyncMock, *, model: str = "text-embedding-3-small", batch: int = 64):
    client = SimpleNamespace(embeddings=SimpleNamespace(create=create), close=AsyncMock())
    return OpenAIEmbeddingProvider(api_key=None, model=model, batch_size=batch, client=client), client


def _response(vectors: list[list[float]], *, reverse: bool = False) -> SimpleNamespace:
    data = [SimpleNamespace(index=i, embedding=v) for i, v in enumerate(vectors)]
    return SimpleNamespace(data=list(reversed(data)) if reverse else data)


def _vec(seed: float, dim: int = 1536) -> list[float]:
    return [seed] * dim


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def test_factory_default_is_fastembed_without_loading_model() -> None:
    provider = create_embedding_provider(make_settings())

    assert isinstance(provider, FastEmbedProvider)
    assert provider.model_name == "BAAI/bge-small-en-v1.5"
    assert provider.dimension == 384
    assert provider._model is None  # lazy: nothing downloaded or loaded


def test_factory_openai() -> None:
    provider = create_embedding_provider(
        make_settings(embedding_provider="openai", openai_api_key="sk-test-key")
    )

    assert isinstance(provider, OpenAIEmbeddingProvider)
    assert (provider.model_name, provider.dimension) == ("text-embedding-3-small", 1536)


def test_factory_unknown_fastembed_model_is_rejected() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="not supported"):
        create_embedding_provider(make_settings(embedding_model="no-such/model"))


def test_openai_unknown_model_rejected() -> None:
    with pytest.raises(EmbeddingConfigurationError):
        OpenAIEmbeddingProvider(api_key=None, model="gpt-4o", client=SimpleNamespace())


def test_openai_without_key_rejected() -> None:
    with pytest.raises(EmbeddingConfigurationError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(api_key=None, model="text-embedding-3-small")


def test_embedding_errors_are_provider_errors() -> None:
    from app.core.errors import ProviderError

    assert issubclass(EmbeddingError, ProviderError)


# --------------------------------------------------------------------------- #
# OpenAI provider (mocked client)
# --------------------------------------------------------------------------- #


async def test_openai_embeds_in_batches_and_keeps_order() -> None:
    calls: list[list[str]] = []

    async def create(model: str, input: list[str]) -> SimpleNamespace:  # noqa: A002
        calls.append(input)
        # Returned out of order: the provider must sort by index.
        return _response([_vec(float(len(t))) for t in input], reverse=True)

    provider, _ = _openai(AsyncMock(side_effect=create), batch=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = await provider.embed_documents(texts)

    assert [len(c) for c in calls] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


async def test_openai_query() -> None:
    provider, _ = _openai(AsyncMock(return_value=_response([_vec(0.5)])))

    assert (await provider.embed_query("q"))[0] == 0.5


async def test_openai_empty_input_makes_no_call() -> None:
    create = AsyncMock()
    provider, _ = _openai(create)

    assert await provider.embed_documents([]) == []
    create.assert_not_called()


def _status_error(cls: type[openai.APIStatusError], code: int) -> openai.APIStatusError:
    response = httpx.Response(code, request=_REQ, headers={"x-request-id": "req_e"})
    return cls("Incorrect API key provided: sk-abc***xyz", response=response, body=None)


@pytest.mark.parametrize(
    ("sdk_error", "expected"),
    [
        (openai.APITimeoutError(request=_REQ), EmbeddingTimeoutError),
        (openai.APIConnectionError(request=_REQ), EmbeddingUnavailableError),
        (_status_error(openai.AuthenticationError, 401), EmbeddingConfigurationError),
        (_status_error(openai.RateLimitError, 429), EmbeddingUnavailableError),
        (_status_error(openai.InternalServerError, 500), EmbeddingResponseError),
        (_status_error(openai.BadRequestError, 400), EmbeddingResponseError),
    ],
)
async def test_openai_errors_translated_without_leaking(sdk_error: Exception, expected: type) -> None:
    provider, _ = _openai(AsyncMock(side_effect=sdk_error))

    with pytest.raises(expected) as exc:
        await provider.embed_documents(["text"])

    assert exc.value.provider == "openai"
    assert exc.value.__cause__ is sdk_error
    assert "sk-abc" not in exc.value.message + (exc.value.debug_detail or "")


@pytest.mark.parametrize(
    "vectors",
    [[], [_vec(0.1), _vec(0.2)], [[0.1] * 10], [[math.nan] * 1536], [[math.inf] * 1536]],
)
async def test_openai_bad_vectors_rejected(vectors: list[list[float]]) -> None:
    provider, _ = _openai(AsyncMock(return_value=_response(vectors)))

    with pytest.raises(EmbeddingResponseError):
        await provider.embed_documents(["one text"])


async def test_openai_aclose() -> None:
    provider, client = _openai(AsyncMock())
    await provider.aclose()
    client.close.assert_awaited_once()


# --------------------------------------------------------------------------- #
# fastembed provider (model loading mocked)
# --------------------------------------------------------------------------- #


class _FakeModel:
    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.calls: list[tuple[str, list[str]]] = []

    def passage_embed(self, texts, batch_size):
        self.calls.append(("passage", list(texts)))
        return [[0.1] * self.dim for _ in texts]

    def query_embed(self, texts, batch_size):
        self.calls.append(("query", list(texts)))
        return [[0.2] * self.dim for _ in texts]


def _fastembed(tmp_path) -> FastEmbedProvider:
    return FastEmbedProvider("BAAI/bge-small-en-v1.5", cache_dir=tmp_path, batch_size=8)


async def test_fastembed_uses_passage_and_query_modes(tmp_path) -> None:
    provider = _fastembed(tmp_path)
    provider._model = model = _FakeModel()

    docs = await provider.embed_documents(["a", "b"])
    query = await provider.embed_query("q")

    assert len(docs) == 2 and docs[0][0] == pytest.approx(0.1)
    assert query[0] == pytest.approx(0.2)
    assert [c[0] for c in model.calls] == ["passage", "query"]


async def test_fastembed_empty_input(tmp_path) -> None:
    provider = _fastembed(tmp_path)
    assert await provider.embed_documents([]) == []
    assert provider._model is None


async def test_fastembed_load_failure_is_unavailable(tmp_path, monkeypatch) -> None:
    import fastembed

    def boom(*_a, **_k):
        raise OSError("network down")

    provider = _fastembed(tmp_path)
    monkeypatch.setattr(fastembed, "TextEmbedding", boom)

    with pytest.raises(EmbeddingUnavailableError) as exc:
        await provider.embed_query("q")
    assert exc.value.debug_detail == "OSError"


async def test_fastembed_wrong_dimension_rejected(tmp_path) -> None:
    provider = _fastembed(tmp_path)
    provider._model = _FakeModel(dim=10)

    with pytest.raises(EmbeddingResponseError):
        await provider.embed_documents(["x"])


async def test_fastembed_runtime_failure(tmp_path) -> None:
    class Broken(_FakeModel):
        def passage_embed(self, texts, batch_size):
            raise RuntimeError("onnx")

    provider = _fastembed(tmp_path)
    provider._model = Broken()

    with pytest.raises(EmbeddingResponseError):
        await provider.embed_documents(["x"])


@pytest.mark.skipif(
    os.environ.get("EDUAGENT_RUN_INTEGRATION") != "1",
    reason="downloads the model; set EDUAGENT_RUN_INTEGRATION=1 to run",
)
async def test_fastembed_real_model_integration() -> None:
    from app.core.config import BACKEND_DIR

    provider = FastEmbedProvider("BAAI/bge-small-en-v1.5", cache_dir=BACKEND_DIR / "data/models")
    docs = await provider.embed_documents(
        ["Newton's second law: force equals mass times acceleration.", "Photosynthesis in plants."]
    )
    query = await provider.embed_query("What is the relation between force and acceleration?")

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert len(query) == 384
    assert cos(query, docs[0]) > cos(query, docs[1])


# --------------------------------------------------------------------------- #
# Shared helpers and fake
# --------------------------------------------------------------------------- #


def test_check_vectors_accepts_valid() -> None:
    assert check_vectors([[0.0, 1.0]], 1, 2, "x") == [[0.0, 1.0]]


async def test_fake_provider_is_deterministic_and_normalised() -> None:
    fake = FakeEmbeddingProvider()
    a = await fake.embed_query("Newton force mass")
    b = await fake.embed_query("Newton force mass")

    assert a == b
    assert sum(x * x for x in a) == pytest.approx(1.0)
