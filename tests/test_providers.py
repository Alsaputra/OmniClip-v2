"""Provider chain tests: 9router is primary, fallbacks keep their order."""
from __future__ import annotations

import dataclasses

import pytest

from omniclip import providers
from omniclip.config import settings


def _with_settings(**overrides):
    return dataclasses.replace(settings, **overrides)


def test_ninerouter_is_the_primary_provider(monkeypatch):
    fake = _with_settings(
        ai_primary_provider="ninerouter",
        ninerouter_key="sk-test",
        groq_api_key="",
        xxnx_key="",
        openrouter_key="",
        ariaseta_key="",
        gemini_api_key="",
    )
    monkeypatch.setattr(providers, "settings", fake)

    chain = providers.build_chain()

    assert [provider.name for provider in chain] == ["ninerouter"]
    assert chain[0].label == "9router"


def test_fallbacks_follow_the_primary(monkeypatch):
    fake = _with_settings(
        ai_primary_provider="ninerouter",
        ninerouter_key="sk-test",
        groq_api_key="gsk-test",
        xxnx_key="xxnx-test",
        openrouter_key="or-test",
        ariaseta_key="ariaseta-test",
        gemini_api_key="gemini-test",
    )
    monkeypatch.setattr(providers, "settings", fake)

    names = [provider.name for provider in providers.build_chain()]

    assert names == ["ninerouter", "groq", "xxnxrouter", "openrouter", "ariaseta", "gemini"]


def test_ninerouter_without_a_key_is_skipped(monkeypatch):
    fake = _with_settings(
        ai_primary_provider="ninerouter",
        ninerouter_key="",
        groq_api_key="",
        xxnx_key="xxnx-test",
        openrouter_key="",
        ariaseta_key="",
        gemini_api_key="",
    )
    monkeypatch.setattr(providers, "settings", fake)

    names = [provider.name for provider in providers.build_chain()]

    assert names == ["xxnxrouter"]


def test_ninerouter_call_uses_plain_chat_completions(monkeypatch):
    fake = _with_settings(
        ninerouter_key="sk-test",
        ninerouter_base_url="http://127.0.0.1:20128/v1",
        ninerouter_model="xn-rt/fp/deepseek-v4.1-flash",
    )
    monkeypatch.setattr(providers, "settings", fake)

    captured: dict = {}

    class FakeResponse:
        status_code = 200
        text = '{"choices":[{"message":{"content":"halo"}}]}'

    class FakeStream(FakeResponse):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield self.text.encode()

    def fake_stream(self, method, url, **kwargs):
        captured.update(url=url, headers=kwargs.get("headers"), body=kwargs.get("json"))
        return FakeStream()

    monkeypatch.setattr(providers.httpx.Client, "stream", fake_stream)

    assert providers.call_ninerouter("system", "user") == "halo"
    assert captured["url"] == "http://127.0.0.1:20128/v1/chat/completions"
    assert captured["body"]["model"] == "xn-rt/fp/deepseek-v4.1-flash"
    assert "response_format" not in captured["body"]
    assert captured["body"]["messages"][0] == {"role": "system", "content": "system"}


def test_fallback_moves_to_the_next_provider(monkeypatch):
    def boom(system_prompt, chunk):
        raise providers.ProviderError("down")

    def ok(system_prompt, chunk):
        return '{"clips": []}'

    chain = [
        providers.Provider(name="ninerouter", label="9router", call=boom),
        providers.Provider(name="xxnxrouter", label="XXNX Router (Fallback)", call=ok),
    ]

    text, label, index = providers.call_with_fallback(chain, "system", "user")

    assert label == "XXNX Router (Fallback)"
    assert index == 1
    assert text == '{"clips": []}'


def test_sse_prefixed_body_is_decoded():
    raw = 'data: {"choices":[{"message":{"content":"ok"}}]}\n\n'

    assert providers._extract_content(raw) == "ok"


def test_all_providers_failing_raises(monkeypatch):
    chain = [providers.Provider(name="ninerouter", label="9router",
                                call=lambda s, c: (_ for _ in ()).throw(providers.ProviderError("down")))]

    with pytest.raises(providers.ProviderError):
        providers.call_with_fallback(chain, "system", "user")


class _Resp:
    def __init__(self, status_code: int, text: str = "", headers: dict | None = None) -> None:
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}


def test_groq_waits_out_a_rate_limit_and_retries(monkeypatch):
    fake = _with_settings(groq_api_key="gsk-test", groq_base_url="https://api.groq.com/openai/v1",
                          groq_chat_model="openai/gpt-oss-120b")
    monkeypatch.setattr(providers, "settings", fake)

    calls: list[int] = []
    slept: list[int] = []

    def fake_deadline(url, headers, body, budget):
        calls.append(1)
        if len(calls) == 1:
            raise providers.ProviderError(
                'HTTP 429: {"error":{"message":"Rate limit reached ... Please try again in 41.2s"}}'
            )
        return '{"choices":[{"message":{"content":"ok"}}]}'

    monkeypatch.setattr(providers, "_deadline_post", fake_deadline)
    monkeypatch.setattr(providers.time, "sleep", lambda seconds: slept.append(seconds))

    assert providers.call_groq("system", "user") == "ok"
    assert len(calls) == 2
    assert slept == [42]


def test_groq_retries_without_json_mode_when_validation_fails(monkeypatch):
    fake = _with_settings(groq_api_key="gsk-test", groq_base_url="https://api.groq.com/openai/v1",
                          groq_chat_model="openai/gpt-oss-120b")
    monkeypatch.setattr(providers, "settings", fake)

    bodies: list[dict] = []

    def fake_deadline(url, headers, body, budget):
        bodies.append(dict(body))
        if len(bodies) == 1:
            raise providers.ProviderError(
                'HTTP 400: {"error":{"message":"Failed to validate JSON.","code":"json_validate_failed"}}'
            )
        return '{"choices":[{"message":{"content":"{\\"clips\\":[]}"}}]}'

    monkeypatch.setattr(providers, "_deadline_post", fake_deadline)

    assert providers.call_groq("system", "user").startswith('{"clips"')
    assert "response_format" in bodies[0]
    assert "response_format" not in bodies[1]


def test_openai_compatible_call_uses_a_deadline(monkeypatch):
    fake = _with_settings(ariaseta_key="key", ariaseta_base_url="https://example.test/v1",
                          ariaseta_model="model")
    monkeypatch.setattr(providers, "settings", fake)

    seen: dict = {}

    def fake_deadline(url, headers, body, budget):
        seen["budget"] = budget
        return '{"choices":[{"message":{"content":"ok"}}]}'

    monkeypatch.setattr(providers, "_deadline_post", fake_deadline)

    assert providers.call_ariaseta("system", "user") == "ok"
    assert seen["budget"] == 180


def test_deadline_post_aborts_a_trickling_response(monkeypatch):
    class Trickle:
        status_code = 200
        text = ""

        def iter_bytes(self):
            yield b"a"
            yield b"b"

        def close(self):
            pass

        def read(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def stream(self, *args, **kwargs):
            return Trickle()

        def close(self):
            pass

    monkeypatch.setattr(providers.httpx, "Client", Client)
    clock = {"now": 0.0}

    def monotonic():
        clock["now"] += 10.0
        return clock["now"]

    monkeypatch.setattr(providers.time, "monotonic", monotonic)

    with pytest.raises(providers.ProviderError):
        providers._deadline_post("https://example.test", {}, {}, budget=5, idle=1)


def test_groq_does_not_retry_a_plain_rejection(monkeypatch):
    fake = _with_settings(groq_api_key="gsk-test", groq_base_url="https://api.groq.com/openai/v1",
                          groq_chat_model="openai/gpt-oss-120b")
    monkeypatch.setattr(providers, "settings", fake)

    calls: list[int] = []

    def fake_deadline(url, headers, body, budget):
        calls.append(1)
        raise providers.ProviderError("HTTP 500: upstream down")

    monkeypatch.setattr(providers, "_deadline_post", fake_deadline)

    with pytest.raises(providers.ProviderError):
        providers.call_groq("system", "user")
    assert len(calls) == 1
