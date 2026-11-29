from app import __version__


def test_health_returns_ok_and_version(client_factory) -> None:
    response = client_factory().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}
