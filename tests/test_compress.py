"""compress_to_fit must never hand back a clip that is still too big to upload."""
from __future__ import annotations

from types import SimpleNamespace

from omniclip import render


def _fake_run(sizes: list[int], *, fail_at: int | None = None):
    """Write the given byte counts on each pass; the last command is the output."""
    calls: list[list[str]] = []

    def fake_run(cmd, timeout=None, env=None, cwd=None):
        calls.append(list(cmd))
        index = len(calls) - 1
        if fail_at is not None and index == fail_at:
            return SimpleNamespace(returncode=1, stdout="", stderr="x264 exploded")
        target = cmd[-1]
        with open(target, "wb") as fh:
            fh.write(b"0" * sizes[min(index, len(sizes) - 1)])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return fake_run, calls


def test_compress_to_fit_accepts_a_passing_result(monkeypatch, tmp_path):
    source = tmp_path / "clip_1.mp4"
    source.write_bytes(b"0" * 2048)
    fake_run, calls = _fake_run([900])
    monkeypatch.setattr(render, "run", fake_run)

    output = render.compress_to_fit(source, max_bytes=1000, duration=178.0)

    assert output is not None and output.is_file()
    assert output.stat().st_size == 900
    assert len(calls) == 1, "a passing first pass should stop the ladder"


def test_compress_to_fit_retries_smaller_when_the_first_pass_overshoots(monkeypatch, tmp_path):
    source = tmp_path / "clip_2.mp4"
    source.write_bytes(b"0" * 2048)
    fake_run, calls = _fake_run([1500, 800])
    monkeypatch.setattr(render, "run", fake_run)

    output = render.compress_to_fit(source, max_bytes=1000, duration=178.0)

    assert output is not None and output.stat().st_size == 800
    assert len(calls) == 2


def test_compress_to_fit_gives_up_instead_of_returning_an_oversized_file(monkeypatch, tmp_path):
    source = tmp_path / "clip_3.mp4"
    source.write_bytes(b"0" * 2048)
    fake_run, calls = _fake_run([1500])
    monkeypatch.setattr(render, "run", fake_run)

    output = render.compress_to_fit(source, max_bytes=1000, duration=178.0)

    assert len(calls) == 3, "every rung of the ladder should be tried first"
    assert output is None, "an oversized result would fail the upload anyway"
    assert not (tmp_path / "clip_3_compact.mp4").exists()


def test_compress_to_fit_returns_none_when_ffmpeg_fails(monkeypatch, tmp_path):
    source = tmp_path / "clip_4.mp4"
    source.write_bytes(b"0" * 2048)
    fake_run, _ = _fake_run([900], fail_at=0)
    monkeypatch.setattr(render, "run", fake_run)

    assert render.compress_to_fit(source, max_bytes=1000, duration=178.0) is None


def test_compress_to_fit_handles_a_missing_input(tmp_path):
    assert render.compress_to_fit(tmp_path / "nope.mp4", 1000, 178.0) is None


def test_compress_to_fit_survives_a_zero_duration(monkeypatch, tmp_path):
    source = tmp_path / "clip_5.mp4"
    source.write_bytes(b"0" * 16)
    fake_run, calls = _fake_run([900])
    monkeypatch.setattr(render, "run", fake_run)
    # A bogus duration must not divide by zero; it should still return None or a
    # path, never raise.
    result = render.compress_to_fit(source, max_bytes=1000, duration=0.0)
    assert calls, "a zero duration should still attempt a compression pass"
    assert result is None or result.is_file()
