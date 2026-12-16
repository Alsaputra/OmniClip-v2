"""Groq subtitles: language detection, sentence translation and word timings."""
from __future__ import annotations

import dataclasses

from omniclip import providers, subtitles
from omniclip.config import settings


def _with_settings(**overrides):
    return dataclasses.replace(settings, **overrides)


def test_detect_language_uses_script_for_cjk():
    assert subtitles.detect_language("我的喉嚨有點疼") == "zh"
    assert subtitles.detect_language("こんにちは") == "ja"


def test_detect_language_separates_indonesian_from_english():
    assert subtitles.detect_language("saya tidak bisa untuk dengan kamu") == "id"
    assert subtitles.detect_language("the video was not for you that day") == "en"
    assert subtitles.detect_language("") is None


def test_split_into_sentences_breaks_on_gaps_and_punctuation():
    words = [
        {"text": "halo", "start_ms": 0, "end_ms": 300},
        {"text": "dunia.", "start_ms": 300, "end_ms": 900},
        {"text": "kita", "start_ms": 5000, "end_ms": 5300},
    ]
    groups = subtitles.split_into_sentences(words)
    assert [len(group) for group in groups] == [2, 1]


def test_spread_translation_stays_inside_the_sentence_window():
    out = subtitles._spread_translation(["my", "throat", "is", "sore"], 1000, 3000)
    assert out[0]["start_ms"] == 1000
    assert out[-1]["end_ms"] == 3000
    assert all(a["start_ms"] <= b["start_ms"] for a, b in zip(out, out[1:]))
    # longer words get a longer slice, so the caption tracks the voice
    assert (out[1]["end_ms"] - out[1]["start_ms"]) > (out[0]["end_ms"] - out[0]["start_ms"])


def test_transcribe_does_not_force_the_subtitle_language(monkeypatch, tmp_path):
    """Sending the subtitle language made Whisper translate the audio."""
    captured: dict = {}

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"language": "chinese", "words": [{"word": "我的", "start": 0.0, "end": 0.4}]}

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured.update(data=data)
        return FakeResponse()

    monkeypatch.setattr(subtitles.httpx, "post", fake_post)
    monkeypatch.setattr(subtitles, "settings", _with_settings(groq_api_key="gsk-test"))

    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")
    result = subtitles.transcribe_with_groq(audio, "gsk-test", None)

    assert "language" not in captured["data"]
    assert result["language"] == "chinese"


def test_ass_generation_never_forwards_the_subtitle_language(monkeypatch, tmp_path):
    """The en/id picker is the caption language, not the spoken language."""
    seen: dict = {}

    def fake_transcribe(path, api_key, language=None, prompt_hint=None):
        seen["language"] = language
        return {"words": [], "language": None}

    monkeypatch.setattr(subtitles, "settings", _with_settings(
        groq_api_key="gsk-test", subtitle_source_language="", subtitle_translate=True))
    monkeypatch.setattr(subtitles, "transcribe_with_groq", fake_transcribe)
    monkeypatch.setattr(subtitles, "refine_words_with_groq", lambda words, *a, **k: words)

    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")
    subtitles.generate_ass_from_cut_audio(audio, 99, subtitle_language="en")

    assert seen["language"] is None


def test_transcribe_uses_configured_source_language(monkeypatch, tmp_path):
    captured: dict = {}

    class FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {"language": "zh", "words": []}

    def fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured.update(data=data)
        return FakeResponse()

    monkeypatch.setattr(subtitles.httpx, "post", fake_post)
    monkeypatch.setattr(subtitles, "settings", _with_settings(groq_api_key="gsk-test", groq_model="whisper-large-v3"))

    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")
    subtitles.transcribe_with_groq(audio, "gsk-test", "zh")
    assert captured["data"]["language"] == "zh"


def test_same_language_skips_translation_and_only_polishes(monkeypatch):
    calls: list[str] = []

    def fake_polish(words, context=None, language=None):
        calls.append("polish")
        return words

    def fake_translate(words, target, context=None):
        calls.append("translate")
        return words

    monkeypatch.setattr(subtitles, "refine_words_with_groq", fake_polish)
    monkeypatch.setattr(subtitles, "translate_words_with_groq", fake_translate)

    words = [{"text": "halo", "start_ms": 0, "end_ms": 300}]
    subtitles.adapt_words_to_language(words, "id", "id")
    assert calls == ["polish"]


def test_cross_language_translates(monkeypatch):
    calls: list[str] = []

    def fake_polish(words, context=None, language=None):
        calls.append("polish")
        return words

    def fake_translate(words, target, context=None):
        calls.append("translate")
        return None

    monkeypatch.setattr(subtitles, "refine_words_with_groq", fake_polish)
    monkeypatch.setattr(subtitles, "translate_words_with_groq", fake_translate)

    words = [{"text": "我的", "start_ms": 0, "end_ms": 300}]
    subtitles.adapt_words_to_language(words, "zh", "en")
    assert calls == ["translate", "polish"]


def test_translation_keeps_source_when_the_model_fails(monkeypatch):
    monkeypatch.setattr(subtitles, "settings", _with_settings(groq_api_key="gsk-test"))
    monkeypatch.setattr(subtitles, "_chat_json", lambda *a, **k: None)

    words = [
        {"text": "我的", "start_ms": 0, "end_ms": 300},
        {"text": "喉嚨", "start_ms": 300, "end_ms": 900},
    ]
    assert subtitles.translate_words_with_groq(words, "en") is None


def test_hanging_punctuation_for_cjk_counts_as_a_sentence_break():
    words = [
        {"text": "我的", "start_ms": 0, "end_ms": 300},
        {"text": "喉嚨有點疼。", "start_ms": 300, "end_ms": 1500},
        {"text": "晚上", "start_ms": 1600, "end_ms": 1900},
    ]
    groups = subtitles.split_into_sentences(words)
    assert [len(group) for group in groups] == [2, 1]


def test_caption_font_switches_for_cjk_only():
    latin = [{"text": "hello", "start_ms": 0, "end_ms": 100}]
    cjk = [{"text": "喉嚨", "start_ms": 0, "end_ms": 100}]
    assert subtitles.resolve_caption_font("Montserrat", latin) == "Montserrat"
    assert subtitles.resolve_caption_font("Montserrat", cjk) != "Montserrat"


def test_groq_follows_the_primary_provider(monkeypatch):
    fake = _with_settings(
        ai_primary_provider="ninerouter",
        ninerouter_key="sk-test",
        groq_api_key="gsk-test",
        xxnx_key="",
        openrouter_key="",
        ariaseta_key="",
        gemini_api_key="",
    )
    monkeypatch.setattr(providers, "settings", fake)

    names = [provider.name for provider in providers.build_chain()]

    assert names == ["ninerouter", "groq"]
    assert providers.build_chain()[1].label == "Groq (Fallback)"


def test_groq_can_be_the_primary_provider(monkeypatch):
    fake = _with_settings(
        ai_primary_provider="groq",
        ninerouter_key="sk-test",
        groq_api_key="gsk-test",
        xxnx_key="",
        openrouter_key="",
        ariaseta_key="",
        gemini_api_key="",
    )
    monkeypatch.setattr(providers, "settings", fake)

    assert providers.build_chain()[0].name == "groq"
