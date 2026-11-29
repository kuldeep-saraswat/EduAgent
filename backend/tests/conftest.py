from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.embeddings import EmbeddingProvider
from app.services.llm import LLMProvider, ProviderFactory
from tests.fakes import FakeEmbeddingProvider

# A non-placeholder key that satisfies the staging/production strength rules
# (>= 32 chars). Test-only value, not a real credential.
STRONG_KEY = "Qz7-Lm2Vx9_Rt4Kp8Nw3Hy6Bd1Fj5Gs0A"

# Every environment variable Settings reads, derived from the model so new
# settings are isolated automatically.
_ENV_VARS = tuple(name.upper() for name in Settings.model_fields)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure no real environment variables or backend/.env leak into tests."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_settings(**overrides: object) -> Settings:
    # Tests never touch disk-backed Qdrant unless a test asks for it.
    overrides.setdefault("qdrant_path", ":memory:")
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def factory_returning(provider: LLMProvider) -> ProviderFactory:
    return lambda _settings, _name: provider


@pytest.fixture
def client_factory() -> Iterator[Callable[..., TestClient]]:
    """Build TestClients for real apps (lifespan runs) with injected dependencies."""
    clients: list[TestClient] = []

    def _build(
        settings: Settings | None = None,
        provider_factory: ProviderFactory | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> TestClient:
        kwargs: dict[str, object] = {"provider_factory": provider_factory} if provider_factory else {}
        # Deterministic fake embedder by default: no model download in tests.
        fake = embedder or FakeEmbeddingProvider()
        kwargs["embedding_factory"] = lambda _settings: fake
        client = TestClient(create_app(settings or make_settings(), **kwargs))
        client.__enter__()  # run lifespan startup
        clients.append(client)
        return client

    yield _build
    for client in clients:
        client.__exit__(None, None, None)
