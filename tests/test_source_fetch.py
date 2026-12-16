"""The source fetch must survive the WARP proxy answering 502 on some tries."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

from omniclip import render
from omniclip.config import settings


def _fake_settings(**overrides):
    return dataclasses.replace(
        settings,
        ytdlp_proxy="",
        ytdlp_cookies="",
        ytdlp_download_attempts=3,
        **overrides,
    )


def _scripted_run(results, written: Path | None = None):
    """Fake run() that replays return codes and writes the file on the last call."""
    calls = []

    def fake_run(cmd, timeout=None, env=None):
        calls.append(list(cmd))
        code = results[len(calls) - 1] if len(calls) <= len(results) else results[-1]
        if code == 0 and written is not None:
            written.write_bytes(b"x" * 32)
        return SimpleNamespace(returncode=code, stdout="", stderr=f"Tunnel connection failed: 502 Bad Gateway ({len(calls)})")

    return fake_run, calls


def test_fetch_source_retries_past_proxy_502(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_1.mp4"
    fake_run, calls = _scripted_run([1, 1, 0], written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10.0, 25.0)

    assert path == raw and raw.is_file()
    assert full is False
    assert len(calls) == 3, "the fetch stopped before the proxy recovered"


def test_fetch_source_falls_back_to_a_full_download(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_2.mp4"
    attempts = 6  # 3 retries x 2 formats, all sectioned, then the full attempt
    fake_run, calls = _scripted_run([1] * attempts + [0], written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10.0, 25.0)

    assert path == raw
    assert full is True, "the last resort must skip the section seek and cut later"
    assert "--download-sections" not in calls[-1]


def test_fetch_source_raises_with_the_last_error(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_3.mp4"
    fake_run, _ = _scripted_run([1])
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    try:
        render._fetch_source("https://youtu.be/x", raw, 10.0, 25.0)
    except RuntimeError as exc:
        assert "502" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a failed fetch must raise")
