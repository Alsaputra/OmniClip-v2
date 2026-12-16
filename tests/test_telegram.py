"""Telegram client resilience: IPv4-only transport, retries, persistence."""
from __future__ import annotations

import dataclasses

import httpx
import pytest

from omniclip import telegram
from omniclip.config import settings


class FakeResponse:
    def __init__(self, status_code: int = 200, text: str = '{"ok":true}',
                 headers: dict | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}

    def json(self):
        return {"ok": self.status_code < 300}


class FakeClient:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self._responses = responses
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, *args, **kwargs):  # noqa: D401 - mirrors httpx
        self.calls += 1
        return self._responses.pop(0)

    def get(self, *args, **kwargs):
        self.calls += 1
        return self._responses.pop(0)


@pytest.fixture
def fake_settings(monkeypatch):
    fake = dataclasses.replace(settings)
    monkeypatch.setattr(telegram, "settings", fake)
    return fake


def test_transport_never_opens_ipv6() -> None:
    transport = telegram._IPv4Transport()
    assert transport._pool._local_address == "0.0.0.0"


def test_send_message_retries_a_stalled_handshake(monkeypatch, fake_settings) -> None:
    monkeypatch.setattr(telegram, "_token", lambda: "token")
    monkeypatch.setattr(telegram, "get_chat_id", lambda chat_id=None: "123")

    state = {"n": 0}

    def flaky_client(timeout):
        state["n"] += 1

        class Client(FakeClient):
            def post(self, *args, **kwargs):
                if state["n"] == 1:
                    raise httpx.ReadTimeout("handshake timed out")
                return FakeResponse()

        return Client([])

    monkeypatch.setattr(telegram, "_client", flaky_client)

    assert telegram.send_message("halo") is True
    assert state["n"] == 2


def test_send_message_does_not_retry_a_content_error(monkeypatch, fake_settings) -> None:
    monkeypatch.setattr(telegram, "_token", lambda: "token")
    monkeypatch.setattr(telegram, "get_chat_id", lambda chat_id=None: "123")

    client = FakeClient([FakeResponse(400, "bad request")])
    monkeypatch.setattr(telegram, "_client", lambda timeout: client)

    assert telegram.send_message("halo") is False
    assert client.calls == 1