"""AI provider chain: 9router as primary, OpenAI-compatible fallbacks after it."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from .config import settings

log = logging.getLogger("omniclip.providers")


class ProviderError(RuntimeError):
    pass


class _BudgetExceeded(RuntimeError):
    """Raised when a provider call outlives its wall-clock budget."""


@dataclass
class Provider:
    name: str
    label: str
    call: Callable[[str, str], str]


def _chat_endpoint(base_url: str) -> str:
    """Accept either an API root (…/v1) or a full chat completions URL."""
    base = (base_url or "").rstrip("/")
    return base if base.endswith("/chat/completions") else f"{base}/chat/completions"


def _deadline_post(url: str, headers: dict, body: dict, budget: int, idle: int = 45) -> str:
    """POST with a hard wall-clock budget and an idle guard.

    httpx's read timeout resets on every received byte, so a provider that
    trickles a few bytes forever never trips it: on 2026-12-15 an analyze call
    sat 20 minutes in OpenRouter receiving 30-byte TLS fragments. Two limits
    apply here: the whole call may not exceed ``budget`` seconds, and reading
    may not stall for ``idle`` seconds. Both are checked around every socket
    read rather than only between body chunks, because a chunk can take minutes
    to arrive.
    """
    started = time.monotonic()
    deadline = started + budget
    last_data = started
    response_holder: dict = {}

    def on_tick() -> None:
        now = time.monotonic()
        if now > deadline:
            raise _BudgetExceeded(f"response exceeded {budget}s budget")
        if now - last_data > idle:
            raise _BudgetExceeded(f"provider sent nothing for {idle}s")

    class Watchdog(threading.Thread):
        """Closes the socket when the budget runs out mid-read."""

        def __init__(self, get_stream) -> None:
            super().__init__(daemon=True)
            self._get_stream = get_stream
            self._stop = threading.Event()

        def run(self) -> None:
            while not self._stop.wait(0.5):
                try:
                    on_tick()
                except _BudgetExceeded:
                    stream = response_holder.get("stream")
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:  # noqa: BLE001 - closing is best effort
                            pass
                    return

        def stop(self) -> None:
            self._stop.set()

    client = httpx.Client(timeout=httpx.Timeout(idle, connect=15), follow_redirects=True)
    watchdog: Watchdog | None = None
    try:
        stream = client.stream("POST", url, headers=headers, json=body)
        entered = stream.__enter__()
        response_holder["stream"] = entered
        watchdog = Watchdog(lambda: response_holder.get("stream"))
        watchdog.start()
        if entered.status_code >= 300:
            entered.read()
            raise ProviderError(f"HTTP {entered.status_code}: {entered.text[:200]}")
        chunks: list[bytes] = []
        for piece in entered.iter_bytes():
            last_data = time.monotonic()
            on_tick()
            chunks.append(piece)
        on_tick()
        return b"".join(chunks).decode("utf-8", "replace")
    except _BudgetExceeded as exc:
        raise ProviderError(str(exc)) from exc
    except httpx.HTTPError as exc:
        # Once the watchdog closes the socket, httpx reports a read error
        # rather than the budget exception; that is still a budget abort.
        if time.monotonic() > deadline:
            raise ProviderError(f"response exceeded {budget}s budget (socket closed)") from exc
        raise ProviderError(str(exc)) from exc
    finally:
        if watchdog:
            watchdog.stop()
        client.close()


def _post_openai_compatible(base_url: str, api_key: str, model: str, system_prompt: str,
                            chunk: str, extras: dict | None = None, timeout: int = 180) -> str:
    if not api_key:
        raise ProviderError(f"missing api key for {model}")
    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chunk},
        ],
        "temperature": 0.4,
    }
    if extras:
        body.update(extras)
    try:
        raw = _deadline_post(
            base_url,
            {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            body,
            timeout,
        )
    except httpx.HTTPError as exc:
        raise ProviderError(str(exc)) from exc
    return _extract_content(raw)


def _extract_content(raw: str) -> str:
    """Decode a chat completion body.

    Handles three shapes: a plain JSON completion (``choices[0].message.content``),
    a server-sent-events response (upstreams answer with ``data:`` chunks even when
    stream is off), and prose-wrapped JSON. For SSE the text of every chunk is
    concatenated, because a single delta chunk carries only a token.
    """
    text = (raw or "").strip()
    if not text:
        raise ProviderError("empty response body")

    if any(line.lstrip().startswith("data:") for line in text.splitlines()):
        parts: list[str] = []
        reasoning: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if not data or data == "[DONE]":
                continue
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or [{}]
            choice = choices[0]
            delta = choice.get("delta") or {}
            message = choice.get("message") or {}
            if delta.get("content"):
                parts.append(delta["content"])
            elif message.get("content"):
                parts.append(message["content"])
            elif delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
        content = "".join(parts)
        if content:
            return content
        # Some reasoning models stream only reasoning_content; fall back to it.
        if reasoning:
            return "".join(reasoning)
        raise ProviderError("SSE stream carried no content")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ProviderError(f"unexpected response shape: {exc}") from exc
        try:
            payload = json.loads(text[start:end + 1])
        except json.JSONDecodeError as inner:
            raise ProviderError(f"unexpected response shape: {inner}") from inner
    try:
        return payload["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise ProviderError(f"unexpected response shape: {exc}") from exc


def call_gemini(system_prompt: str, chunk: str) -> str:
    if not settings.gemini_api_key:
        raise ProviderError("gemini api key missing")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": chunk}]}],
        "generationConfig": {"temperature": 0.4},
    }
    try:
        # The key travels in a header, not a query string, so an error string
        # logged by the chain cannot leak it.
        raw = _deadline_post(url, {"x-goog-api-key": settings.gemini_api_key}, body, 180)
    except httpx.HTTPError as exc:
        raise ProviderError(str(exc)) from exc
    try:
        payload = json.loads(raw)
        parts = payload["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts)
    except (ValueError, KeyError, IndexError) as exc:
        raise ProviderError(f"unexpected gemini shape: {exc}") from exc


def call_ariaseta(system_prompt: str, chunk: str) -> str:
    return _post_openai_compatible(
        _chat_endpoint(settings.ariaseta_base_url), settings.ariaseta_key, settings.ariaseta_model, system_prompt, chunk
    )


def call_groq(system_prompt: str, chunk: str) -> str:
    """Groq chat completions. JSON mode works here, unlike 9router.

    The free tier allows 8000 tokens per minute. A chunk that trips the cap is
    answered with 429 or 413 and the call retries once after the window resets;
    without this the chain skipped straight to a slower provider. Groq's strict
    JSON mode also rejects valid prose with ``400 json_validate_failed`` and an
    empty generation, so that case is retried without ``response_format``.
    """
    body = {
        "model": settings.groq_chat_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chunk},
        ],
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }
    last_error = ""
    for attempt in (1, 2, 3):
        try:
            raw = _deadline_post(
                _chat_endpoint(settings.groq_base_url),
                {"Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"},
                body,
                180,
            )
            return _extract_content(raw)
        except ProviderError as exc:
            last_error = str(exc)
            if "HTTP 413" in last_error or "HTTP 429" in last_error:
                if attempt == 1:
                    time.sleep(groq_cooldown_seconds_text(last_error))
                continue
            if "HTTP 400" in last_error and "json_validate_failed" in last_error:
                body.pop("response_format", None)
                continue
            raise
        except httpx.HTTPError as exc:
            raise ProviderError(str(exc)) from exc
    raise ProviderError(last_error)


def groq_cooldown_seconds_text(error: str, default: int = 20) -> int:
    match = re.search(r"try again in ([\d.]+)", error or "")
    if match:
        try:
            return max(1, min(60, int(float(match.group(1))) + 1))
        except ValueError:
            pass
    return default


def call_tokenrouter(system_prompt: str, chunk: str) -> str:
    return _post_openai_compatible(
        _chat_endpoint(settings.tokenrouter_base_url),
        settings.tokenrouter_key,
        settings.tokenrouter_model,
        system_prompt,
        chunk,
    )


def call_openrouter(system_prompt: str, chunk: str) -> str:
    return _post_openai_compatible(
        _chat_endpoint(settings.openrouter_base_url),
        settings.openrouter_key,
        settings.openrouter_model,
        system_prompt,
        chunk,
        extras={"response_format": {"type": "json_object"}},
    )


def call_xxnx(system_prompt: str, chunk: str) -> str:
    return _post_openai_compatible(
        _chat_endpoint(settings.xxnx_base_url), settings.xxnx_key, settings.xxnx_model, system_prompt, chunk
    )


def call_ninerouter(system_prompt: str, chunk: str) -> str:
    # 9router's JSON mode mangles the body (verified: `{"a": # 1}`), so it stays
    # on the plain chat contract. Streaming is off, but some upstreams still
    # answer with SSE, which _extract_content already unwraps.
    return _post_openai_compatible(
        _chat_endpoint(settings.ninerouter_base_url),
        settings.ninerouter_key,
        settings.ninerouter_model,
        system_prompt,
        chunk,
    )


def build_chain() -> list[Provider]:
    chain: list[Provider] = []
    seen: set[str] = set()

    def add(name: str, label: str, fn: Callable[[str, str], str], key: str) -> None:
        if name in seen or not key:
            return
        seen.add(name)
        chain.append(Provider(name=name, label=label, call=fn))

    primary = (settings.ai_primary_provider or "ninerouter").lower()
    if primary == "tokenrouter":
        add("tokenrouter", "TokenRouter", call_tokenrouter, settings.tokenrouter_key)
    elif primary == "ariaseta":
        add("ariaseta", "Ariaseta", call_ariaseta, settings.ariaseta_key)
    elif primary == "gemini":
        add("gemini", "Gemini", call_gemini, settings.gemini_api_key)
    elif primary == "groq":
        add("groq", "Groq", call_groq, settings.groq_api_key)
    else:
        add("ninerouter", "9router", call_ninerouter, settings.ninerouter_key)

    add("groq", "Groq (Fallback)", call_groq, settings.groq_api_key)
    add("xxnxrouter", "XXNX Router (Fallback)", call_xxnx, settings.xxnx_key)
    add("openrouter", "OpenRouter (Fallback)", call_openrouter, settings.openrouter_key)
    add("ariaseta", "Ariaseta (Fallback)", call_ariaseta, settings.ariaseta_key)
    add("gemini", "Gemini (Fallback)", call_gemini, settings.gemini_api_key)
    return chain


def call_with_fallback(chain: list[Provider], system_prompt: str, chunk: str, start_index: int = 0) -> tuple[str, str, int]:
    """Return (text, label, index_used). Raises ProviderError when all fail."""
    last_error: Exception | None = None
    for index in range(start_index, len(chain)):
        provider = chain[index]
        try:
            return provider.call(system_prompt, chunk), provider.label, index
        except ProviderError as exc:
            last_error = exc
            log.warning("%s failed: %s", provider.label, exc)
    raise ProviderError(str(last_error) if last_error else "no providers configured")
