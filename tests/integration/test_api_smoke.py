from __future__ import annotations

from fastapi.testclient import TestClient

from pattern_find.main import create_app


def test_app_factory_exposes_openapi() -> None:
    app = create_app()
    assert app.title == "Pattern Find"
    assert any(route.path == "/api/health" for route in app.routes)

