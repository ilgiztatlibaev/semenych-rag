"""The public regression suite never opens network connections."""
import socket
import urllib.request
import httpx
import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Network access is forbidden in unit/regression tests')
    # Do not block Windows asyncio's internal loopback socketpair. Block the
    # actual HTTP transports used by every RAG/LLM backend instead.
    async def blocked_async(*args, **kwargs):
        return blocked(*args, **kwargs)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', blocked)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', blocked_async)
    monkeypatch.setattr(urllib.request, 'urlopen', blocked)
