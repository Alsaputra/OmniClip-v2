from pathlib import Path

from omniclip.subtitles import (
    _pick_subtitle_file,
    _subtitle_lang_of,
    _subtitle_rank,
)

PREFIX = "subs_9"
FILES = [
    Path("subs_9_en.en.json3"),
    Path("subs_9_en.en-orig.json3"),
    Path("subs_9_en.en-uYU-mmqFLq8.json3"),
    Path("subs_9_en.id.json3"),
    Path("subs_9_id.id.json3"),
]


def test_language_of_reads_track_after_requested_locale():
    assert _subtitle_lang_of(Path("subs_9_en.id.json3"), PREFIX) == "id"
    assert _subtitle_lang_of(Path("subs_9_id.id.json3"), PREFIX) == "id"
    assert _subtitle_lang_of(Path("subs_9_en.en.json3"), PREFIX) == "en"


def test_rank_prefers_asr_over_manual_upload():
    assert _subtitle_rank(Path("subs_9_en.en.json3"), PREFIX) == 0
    assert _subtitle_rank(Path("subs_9_en.en-orig.json3"), PREFIX) == 1
    assert _subtitle_rank(Path("subs_9_en.en-uYU-mmqFLq8.json3"), PREFIX) == 2


def test_pick_ignores_broken_manual_track():
    assert _pick_subtitle_file(FILES, "en", PREFIX).name == "subs_9_en.en.json3"
    assert _pick_subtitle_file(FILES, "id", PREFIX).name == "subs_9_id.id.json3"


def test_pick_falls_back_when_language_missing():
    assert _pick_subtitle_file(FILES, "ja", PREFIX) is not None
