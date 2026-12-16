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
    """Fake run() that replays return codes and writes the file on success."""
    calls = []

    def fake_run(cmd, timeout=None, env=None):
        calls.append(list(cmd))
        code = results[len(calls) - 1] if len(calls) <= len(results) else results[-1]
        if code == 0 and written is not None:
            written.write_bytes(b"x" * 32)
        return SimpleNamespace(returncode=code, stdout="", stderr=f"Tunnel connection failed: 502 Bad Gateway ({len(calls)})")

    return fake_run, calls


def _fetch_calls(calls):
    return [call for call in calls if "yt-dlp" in str(call[0])]


def test_fetch_source_retries_past_proxy_502(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_1.mp4"
    fake_run, calls = _scripted_run([1, 1, 0], written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10.0, 25.0)

    assert path == raw and raw.is_file()
    assert full is False
    downloads = _fetch_calls(calls)
    assert len(downloads) == 3, "the fetch stopped before the proxy recovered"
    assert "--download-sections" in downloads[-1]


def test_fetch_source_falls_back_to_a_full_download(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_2.mp4"
    attempts = 6  # 3 retries x 2 formats, all sectioned, then the full attempt
    fake_run, calls = _scripted_run([1] * attempts + [0], written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10.0, 25.0)

    assert path == raw
    assert full is True, "the last resort must skip the section seek and cut later"
    assert "--download-sections" not in _fetch_calls(calls)[-1]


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


def test_probe_media_reads_both_stream_lengths(monkeypatch, tmp_path):
    media = tmp_path / "temp_cut_9.mp4"

    def fake_run(cmd, timeout=None, env=None):
        return SimpleNamespace(returncode=0, stdout="video,178.000000\naudio,110.770000\n", stderr="")

    monkeypatch.setattr(render, "run", fake_run)

    assert render.probe_media(media) == {"video_s": 178.0, "audio_s": 110.77}


def test_probe_media_ignores_streams_without_a_duration(monkeypatch, tmp_path):
    media = tmp_path / "temp_cut_9.mp4"

    def fake_run(cmd, timeout=None, env=None):
        return SimpleNamespace(returncode=0, stdout="video,N/A\naudio,\nsubtitle,N/A\n", stderr="")

    monkeypatch.setattr(render, "run", fake_run)

    assert render.probe_media(media) == {"video_s": 0.0, "audio_s": 0.0}


def test_a_url_source_is_never_treated_as_a_local_file(monkeypatch):
    """Path("https://...").is_file() raises when cwd is unreadable."""
    assert render._local_source("https://youtu.be/x") is None
    assert render._local_source("") is None


def test_a_local_source_file_is_used_as_is(tmp_path):
    clip = tmp_path / "source.mp4"
    clip.write_bytes(b"x" * 8)

    assert render._local_source(str(clip)) == clip
    assert render._local_source(str(tmp_path / "missing.mp4")) is None


def test_section_windows_split_a_long_window_into_sixty_second_pieces():
    windows = render._section_windows(100.0, 186.52)

    assert windows[0][0] == 100.0
    assert windows[-1][1] == 186.52
    assert all(end - start <= 60.05 for start, end in windows)
    assert round(sum(end - start for start, end in windows), 2) == 86.52


def test_section_windows_keep_a_short_window_whole():
    assert render._section_windows(10.0, 50.0) == [(10.0, 50.0)]


def test_audio_is_truncated_only_when_a_real_track_stops_early(monkeypatch, tmp_path):
    video = tmp_path / "temp_raw_4.mp4"
    video.write_bytes(b"x" * 32)
    reports = {"has_audio": True, "video_s": 178.0, "audio_s": 110.77}

    def fake_has_audio(path):
        return reports["has_audio"]

    def fake_probe(path):
        return {"video_s": reports["video_s"], "audio_s": reports["audio_s"]}

    monkeypatch.setattr(render, "has_audio_stream", fake_has_audio)
    monkeypatch.setattr(render, "probe_media", fake_probe)

    assert render.audio_is_truncated(video) is True
    reports["audio_s"] = 178.0
    assert render.audio_is_truncated(video) is False
    reports["has_audio"] = False
    reports["audio_s"] = 0.0
    assert render.audio_is_truncated(video) is False


def _media_run(attempts: list[tuple[float, float] | None], written: Path | None = None):
    """yt-dlp that succeeds in turn, then ffprobe reporting scripted stream lengths.

    ``None`` means "that attempt failed before writing a file"; a tuple is the
    (audio, video) duration of the file that attempt produced.
    """
    state = {"attempt": 0, "audio_calls": 0}

    def fake_run(cmd, timeout=None, env=None):
        if "ffprobe" in Path(str(cmd[0])).name:
            if "-select_streams" in cmd:
                return SimpleNamespace(returncode=0, stdout="1\n", stderr="")
            index = min(state["audio_calls"], len(attempts) - 1)
            state["audio_calls"] += 1
            lengths = attempts[index]
            stdout = "" if lengths is None else (
                f"video,{lengths[1]:.6f}\naudio,{lengths[0]:.6f}\n"
            )
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        index = min(state["attempt"], len(attempts) - 1)
        state["attempt"] += 1
        if attempts[index] is None:
            return SimpleNamespace(returncode=1, stdout="", stderr="Tunnel connection failed: 502")
        if written is not None:
            written.write_bytes(b"x" * 32)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run, state


def test_fetch_source_rejects_a_window_with_half_its_audio(monkeypatch, tmp_path):
    """Job 58's download had 178s of video and 110.8s of sound."""
    raw = tmp_path / "temp_raw_58.mp4"
    fake_run, _ = _media_run([(110.77, 178.0)] * 20, written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    try:
        render._fetch_source("https://youtu.be/x", raw, 10549.85, 10599.85)
    except RuntimeError as exc:
        assert "truncated audio" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a short audio track must not be accepted")


def test_fetch_source_accepts_a_window_after_a_truncated_try(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_59.mp4"
    fake_run, _ = _media_run([(30.0, 52.5), (52.5, 52.5)], written=raw)
    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "run", fake_run)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10.0, 62.5)

    assert path == raw and full is False
    assert raw.is_file()


def test_long_window_is_downloaded_in_pieces_and_joined(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_61.mp4"
    downloaded: list[str] = []
    joined: list[list[Path]] = []

    def fake_download(base, source, target: Path, start, end):
        downloaded.append(f"{start:.3f}-{end:.3f}")
        target.write_bytes(b"x" * 32)
        return ""

    def fake_concat(parts, target: Path):
        joined.append(list(parts))
        target.write_bytes(b"y" * 64)
        for part in parts:
            part.unlink(missing_ok=True)
        return True

    monkeypatch.setattr(render, "settings", _fake_settings())
    monkeypatch.setattr(render, "_download_section", fake_download)
    monkeypatch.setattr(render, "_concat_media", fake_concat)

    path, full = render._fetch_source("https://youtu.be/x", raw, 10547.85, 10734.37)

    assert path == raw and raw.is_file()
    assert full is False
    assert len(downloaded) == 4, downloaded
    assert downloaded[0].endswith("-10607.850")
    assert downloaded[-1].endswith("-10734.370")
    assert len(joined[-1]) == 4
    assert not any(part.exists() for part in joined[-1]), "the pieces must be cleaned up"


def test_silent_source_is_not_reported_as_truncated(monkeypatch, tmp_path):
    raw = tmp_path / "temp_raw_60.mp4"
    raw.write_bytes(b"x" * 32)

    def fake_run(cmd, timeout=None, env=None):
        if "-select_streams" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="video,12.000000\n", stderr="")

    monkeypatch.setattr(render, "run", fake_run)

    assert render.audio_is_truncated(raw) is False
