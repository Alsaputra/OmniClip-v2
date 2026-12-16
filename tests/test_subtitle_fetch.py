"""Subtitle fetching must survive proxy 502 and YouTube 429 on one track."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

from omniclip import subtitles
from omniclip.config import settings


def _settings(attempts: int = 3):
    return dataclasses.replace(settings, ytdlp_subtitle_attempts=attempts, ytdlp_proxy="")


SAMPLE = "1\n00:00:00,000 --> 00:00:02,000\nHello there\n"
URL = "https://youtu.be/x"


def _prefix(url: str = URL, language: str = "id") -> str:
    return f"subs_{abs(hash(url + language))}"


def test_fetch_retries_until_a_track_arrives(monkeypatch, tmp_path):
    """First call fails like the proxy does, second returns a file."""
    calls = []
    name = f"{_prefix()}_en.srt"

    def fake_run(cmd, timeout=None):
        calls.append(list(cmd))
        if len(calls) == 2:
            (tmp_path / name).write_text(SAMPLE, encoding="utf-8")
        return SimpleNamespace(returncode=0 if len(calls) == 2 else 1,
                               stdout="", stderr="ERROR: Unable to download video subtitles for 'id': HTTP Error 429")

    monkeypatch.setattr(subtitles, "settings", _settings())
    monkeypatch.setattr(subtitles, "SUBTITLE_DIR", tmp_path)
    monkeypatch.setattr(subtitles, "run", fake_run)

    content = subtitles.extract_subtitles_from_url(URL, "id")

    assert content == SAMPLE
    assert len(calls) == 2, "the fetch gave up instead of retrying"


def test_fetch_ignores_a_single_failing_track(monkeypatch, tmp_path):
    """--ignore-errors keeps YouTube from killing the whole fetch over one 429."""
    seen = []
    name = f"{_prefix()}_en.srt"

    def fake_run(cmd, timeout=None):
        seen.append(list(cmd))
        (tmp_path / name).write_text(SAMPLE, encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subtitles, "settings", _settings())
    monkeypatch.setattr(subtitles, "SUBTITLE_DIR", tmp_path)
    monkeypatch.setattr(subtitles, "run", fake_run)

    subtitles.extract_subtitles_from_url(URL, "id")

    assert "--ignore-errors" in seen[0]


def test_fetch_gives_up_after_the_last_attempt(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, timeout=None):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=1, stdout="", stderr="ERROR: Tunnel connection failed: 502 Bad Gateway")

    monkeypatch.setattr(subtitles, "settings", _settings(attempts=3))
    monkeypatch.setattr(subtitles, "SUBTITLE_DIR", tmp_path)
    monkeypatch.setattr(subtitles, "run", fake_run)

    assert subtitles.extract_subtitles_from_url(URL, "id") is None
    assert len(calls) == 3
