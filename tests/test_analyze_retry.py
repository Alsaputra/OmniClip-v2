"""Chunk analysis retries: a rate-limited section must not be dropped for good."""
from __future__ import annotations

from omniclip import analyze, providers


def _chain(fn):
    return [providers.Provider(name="fake", label="Fake", call=fn)]


def test_failed_chunk_is_retried_and_recovered(monkeypatch):
    attempts: dict[int, int] = {}
    slept: list[int] = []

    def fake_call(system_prompt, user_prompt):
        index = int(user_prompt.split("Bagian ")[1].split(" ")[0]) - 1
        attempts[index] = attempts.get(index, 0) + 1
        # The first round fails every chunk, the retry succeeds.
        if attempts[index] == 1:
            raise providers.ProviderError("HTTP 429: rate limited")
        return f'{{"judul_ide": "chunk {index}"}}', "Fake", 0

    monkeypatch.setattr(analyze.prompts, "build_user_prompt",
                        lambda chunk, index, total, kind: f"Bagian {index + 1} dari {total}\n{chunk}")
    monkeypatch.setattr(analyze.time, "sleep", lambda seconds: slept.append(seconds))

    results, failures = analyze._analyze_chunks(
        _chain(fake_call), "system", ["a", "b"], "vlog", workers=2, retries=1, cooldown=5
    )

    assert failures == []
    assert sorted(index for index, _, _ in results) == [0, 1]
    assert attempts == {0: 2, 1: 2}
    assert slept == [5]


def test_chunk_that_keeps_failing_is_reported(monkeypatch):
    calls: list[str] = []

    def fake_call(system_prompt, user_prompt):
        calls.append(user_prompt)
        raise providers.ProviderError("HTTP 522: upstream down")

    monkeypatch.setattr(analyze.prompts, "build_user_prompt",
                        lambda chunk, index, total, kind: f"Bagian {index + 1} dari {total}")
    monkeypatch.setattr(analyze.time, "sleep", lambda seconds: None)

    results, failures = analyze._analyze_chunks(
        _chain(fake_call), "system", ["a"], "vlog", workers=1, retries=2, cooldown=1
    )

    assert results == []
    assert [index for index, _ in failures] == [0]
    assert len(calls) == 3