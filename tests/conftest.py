"""
conftest.py — shared pytest fixtures and hooks.

The `integration` mark is registered here so pytest does not emit warnings.
All tests marked with @pytest.mark.integration are automatically skipped when
the live API at http://localhost:8000 is unreachable (connection refused, DNS
failure, or a non-2xx /health response).
"""

import pytest
import requests

API_BASE = "http://localhost:8000"
_HEALTH_URL = f"{API_BASE}/health"


def _api_is_up() -> bool:
    """Return True only when the live API responds with status 'ok'."""
    try:
        r = requests.get(_health_url(), timeout=3)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def _health_url() -> str:
    return _HEALTH_URL


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests as live-API integration tests (skipped when API is down)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip every integration-marked test when the API is unreachable."""
    if _api_is_up():
        return  # Nothing to skip — API is up.

    skip_marker = pytest.mark.skip(
        reason="Live API at http://localhost:8000 is unreachable — skipping integration tests"
    )
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def api_base():
    """Return the base URL for the live API."""
    return API_BASE


@pytest.fixture(scope="session")
def session():
    """A requests.Session shared across the whole test session."""
    s = requests.Session()
    yield s
    s.close()
