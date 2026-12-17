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
    # The window is used evenly, so no word swallows another's slice.
    assert all(a["end_ms"] <= b["end_ms"] + 1 for a, b in zip(out, out[1:]))


def test_spread_translation_follows_the_spoken_word_timing():
    """Equal slices ignored how the sentence was delivered."""
    source = [
        {"text": "dan", "start_ms": 0, "end_ms": 120},
        {"text": "kemudian", "start_ms": 120, "end_ms": 260},
        {"text": "dia", "start_ms": 260, "end_ms": 380},
        {"text": "berhenti", "start_ms": 3000, "end_ms": 3400},
    ]
    out = subtitles._spread_translation(
        ["and", "then", "he", "stops"], 0, 3400, source_words=source)
    # The 2.6s pause stays silent: no translated word is left holding the
    # screen while nobody speaks, so the highlight cannot run ahead of the
    # voice across the gap.
    for word in out[:2]:
        assert word["end_ms"] <= 380, out
    for word in out[2:]:
        assert word["start_ms"] >= 3000, out
    assert out[-1]["end_ms"] == 3400


def test_hallucinated_transcription_is_rejected():
    loop = []
    for offset in (0, 30000, 60000, 90000):
        loop.append({"text": "KAMU", "start_ms": offset, "end_ms": offset + 320})
        loop.append({"text": "MENINGGAL", "start_ms": offset + 320, "end_ms": offset + 360})
    assert subtitles.is_hallucinated_transcription(loop)

    honest = [
        {"text": "nah", "start_ms": 0, "end_ms": 200},
        {"text": "baru", "start_ms": 200, "end_ms": 450},
        {"text": "live", "start_ms": 450, "end_ms": 900},
        {"text": "oke", "start_ms": 1000, "end_ms": 1200},
        {"text": "kita", "start_ms": 1200, "end_ms": 1500},
        {"text": "mulai", "start_ms": 1500, "end_ms": 1900},
    ]
    assert not subtitles.is_hallucinated_transcription(honest)


def test_sparse_transcription_is_rejected_against_the_clip_length():
    # Job 58: 65 words, 21% coverage, a 28-second hole, clip is 178 seconds.
    sparse = [
        {"text": "KAMU", "start_ms": 0, "end_ms": 400},
        {"text": "MENINGGAL", "start_ms": 400, "end_ms": 900},
        {"text": "anjir", "start_ms": 140000, "end_ms": 140400},
        {"text": "sumpah", "start_ms": 140400, "end_ms": 141000},
        {"text": "ok", "start_ms": 170000, "end_ms": 170400},
    ]
    assert subtitles.is_sparse_transcription(sparse, 178000)
    # Words only inside a short window at the start: full coverage inside
    # the first/last span, but 150 seconds of clip with no words at all.
    head_only = [
        {"text": f"w{i}", "start_ms": i * 500, "end_ms": i * 500 + 450} for i in range(20)
    ]
    assert subtitles.is_sparse_transcription(head_only, 178000)
    # A dense clip that covers the whole length is accepted.
    dense = [
        {"text": f"w{i}", "start_ms": i * 1000, "end_ms": i * 1000 + 800} for i in range(80)
    ]
    assert not subtitles.is_sparse_transcription(dense, 80000)
    assert not subtitles.is_sparse_transcription([], 80000)


def test_sparse_whisper_falls_back_to_the_youtube_transcript(monkeypatch, tmp_path):
    """Whisper dropped most of job 58; the captions must use the real transcript."""
    sparse = [
        {"text": "KAMU", "start_ms": 0, "end_ms": 400},
        {"text": "MENINGGAL", "start_ms": 400, "end_ms": 900},
    ]
    transcript = [
        {"text": f"kata{i}", "start_ms": i * 400, "end_ms": i * 400 + 380} for i in range(200)
    ]
    monkeypatch.setattr(subtitles, "settings", _with_settings(
        groq_api_key="gsk-test", subtitle_source_language="", subtitle_translate=False,
        subtitle_ariaseta_editor=False))
    monkeypatch.setattr(subtitles, "transcribe_with_groq", lambda *a, **k: {"words": sparse, "language": "Indonesian"})
    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")

    ass_path = subtitles.generate_ass_from_cut_audio(
        audio, 58, transcript, 0, 80000, duration_sec=80.0, subtitle_language="id")
    content = open(ass_path, encoding="utf-8").read()
    assert "KATA199" in content.upper()
    assert "MENINGGAL" not in content.upper()


def test_sparse_whisper_is_rescued_by_chunked_transcription(monkeypatch, tmp_path):
    """Job 76: one pass stopped hearing speech after a pause; 20 s chunks heard it."""
    sparse = [
        {"text": "sengaja", "start_ms": 0, "end_ms": 300},
        {"text": "guys", "start_ms": 300, "end_ms": 700},
        {"text": "Clip", "start_ms": 30000, "end_ms": 30400},
        {"text": "Dash", "start_ms": 60000, "end_ms": 60400},
    ]
    chunk_calls: list[dict] = []
    offsets = iter([0, 0])

    def fake_chunks(audio_path, api_key, language=None, duration_ms=0):
        chunk_calls.append({"language": language, "duration_ms": duration_ms})
        start = next(offsets)
        return {
            "words": [
                {"text": f"kata{i}",
                 "start_ms": start + i * 500, "end_ms": start + i * 500 + 400}
                for i in range(40)
            ],
            "language": "Indonesian",
        }

    monkeypatch.setattr(subtitles, "settings", _with_settings(
        groq_api_key="gsk-test", subtitle_source_language="", subtitle_translate=False,
        subtitle_ariaseta_editor=False))
    monkeypatch.setattr(subtitles, "transcribe_with_groq", lambda *a, **k: {"words": sparse, "language": "Indonesian"})
    monkeypatch.setattr(subtitles, "transcribe_in_chunks", fake_chunks)
    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")

    # Use a fallback transcript that must NOT win once chunks are usable.
    transcript = [{"text": "salah", "start_ms": i * 1000, "end_ms": i * 1000 + 900} for i in range(20)]
    ass_path = subtitles.generate_ass_from_cut_audio(
        audio, 76, transcript, 0, 20000, duration_sec=20.0, subtitle_language="id")
    content = open(ass_path, encoding="utf-8").read().upper()
    assert "KATA0" in content
    assert "SALAH" not in content
    assert "CLIP" not in content
    assert chunk_calls[0]["language"] is None


def test_transcribe_in_chunks_joins_windows_with_offsets(monkeypatch, tmp_path):
    """Each window is shifted by its start, prompted by the previous one, and loops are dropped."""
    audio = tmp_path / "cut.mp3"
    audio.write_bytes(b"fake-mp3")
    def fake_mkdtemp(prefix=None, dir=None):
        path = tmp_path / "scratch"
        path.mkdir(exist_ok=True)
        return str(path)

    monkeypatch.setattr(subtitles.tempfile, "mkdtemp", fake_mkdtemp)

    def fake_run(cmd, timeout=600, cwd=None, env=None):
        __import__("pathlib").Path(cmd[-1]).write_bytes(b"chunk")
        class R:
            returncode = 0
            stderr = ""
        return R()

    monkeypatch.setattr(subtitles, "run", fake_run)
    seen: list[dict] = []

    def fake_transcribe(path, api_key, language=None, prompt_hint=None):
        seen.append({"path": str(path), "hint": prompt_hint})
        index = len(seen) - 1
        if index == 2:
            # a looped hallucination must be dropped, not merged
            return {"words": [{"text": "KAMU", "start_ms": 0, "end_ms": 300}] * 10, "language": "Indonesian"}
        return {
            "words": [
                {"text": "sengaja" if index == 0 else "konten", "start_ms": 100, "end_ms": 500},
            ],
            "language": "Indonesian",
        }

    monkeypatch.setattr(subtitles, "transcribe_with_groq", fake_transcribe)
    monkeypatch.setattr(subtitles, "is_hallucinated_transcription", lambda words: len(words) > 3)
    result = subtitles.transcribe_in_chunks(audio, "gsk-test", None, duration_ms=50000)
    # third window (40 s) was a loop and is dropped; first two keep their offsets
    assert [w["start_ms"] for w in result["words"]] == [100, 20100]
    assert seen[1]["hint"] == "sengaja"
    assert seen[2]["hint"] == "konten"


def test_language_names_compare_equal_to_codes():
    assert subtitles.language_code("Indonesian") == "id"
    assert subtitles.language_code("chinese") == "zh"
    assert subtitles.language_code("id-ID") == "id"
    assert subtitles.language_code("auto") is None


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


def test_backwards_word_timings_are_repaired():
    """Whisper emitted PES at 6000ms then ANJUR at 5520ms on a real clip."""
    words = [
        {"text": "LEWAT", "start_ms": 5940, "end_ms": 6000},
        {"text": "PES", "start_ms": 6000, "end_ms": 6480},
        {"text": "ANJUR", "start_ms": 5520, "end_ms": 6480},
        {"text": "PERTESAN", "start_ms": 6480, "end_ms": 6960},
    ]
    fixed = subtitles.repair_word_timings(words)
    # Text order is what the viewer reads; it must survive the repair.
    assert [w["text"] for w in fixed] == ["LEWAT", "PES", "ANJUR", "PERTESAN"]
    starts = [w["start_ms"] for w in fixed]
    assert starts == sorted(starts)
    # No word is still on screen when the next one is being spoken, so two
    # highlights can never fire 20ms apart.
    for earlier, later in zip(fixed, fixed[1:]):
        assert earlier["end_ms"] <= later["start_ms"] + 1, (earlier, later)
    assert all(word["end_ms"] > word["start_ms"] for word in fixed)
    # The overlapping pair shares one window instead of one stealing it all.
    assert fixed[1]["start_ms"] >= 6000
    assert fixed[2]["end_ms"] <= 6480


def test_repair_keeps_words_inside_the_voice_they_were_given():
    words = [{"text": f"w{i}", "start_ms": 1000 + i * 200, "end_ms": 1200 + i * 200} for i in range(5)]
    fixed = subtitles.repair_word_timings(words)
    assert [w["start_ms"] for w in fixed] == [1000, 1200, 1400, 1600, 1800]
    assert all(w["end_ms"] - w["start_ms"] >= 40 for w in fixed)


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
