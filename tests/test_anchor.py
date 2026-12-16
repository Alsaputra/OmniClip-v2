"""Anchoring keeps model quotes but not model timestamps."""
from omniclip.analyze import anchor_segment, build_timestamped_transcript


def make_words(pairs):
    """[(text, start_sec, end_sec), ...] -> transcript word list."""
    return [
        {"text": text, "start_ms": int(start * 1000), "end_ms": int(end * 1000)}
        for text, start, end in pairs
    ]


def test_timestamped_transcript_has_clock_prefixes():
    words = make_words([("Hello", 0, 0.4), ("there.", 0.4, 0.9)])
    text = build_timestamped_transcript(words)
    assert text.startswith("00:00:00 Hello there.")


def test_anchor_uses_real_word_times_not_model_times():
    words = make_words([
        ("filler", 0, 60),
        ("the", 600, 600.2),
        ("robot", 601, 601.2),
        ("sings", 602, 602.2),
        ("and", 603, 603.2),
        ("then", 604, 604.2),
        ("it", 605, 605.2),
        ("stops.", 606, 606.2),
    ])
    segment = {
        "judul_ide": "Robot",
        "start_phrase": "the robot",
        "end_phrase": "it stops",
        "start_time": "00:02:00",
        "end_time": "00:02:20",
        "keep_segments": [{"start": "00:02:00", "end": "00:02:20"}],
    }
    anchored = anchor_segment(words, dict(segment))
    assert anchored is not None
    assert anchored["start_time"] == "00:10:00"
    assert anchored["keep_segments"][0]["start"] == "00:10:00"
    assert anchored["hook_v2_segments"][0]["start"] == "00:10:00"


def test_anchor_drops_segment_when_phrase_is_missing():
    words = make_words([("completely", 0, 1), ("different", 1, 2)])
    segment = {"judul_ide": "Imaginary", "start_phrase": "not spoken here",
               "start_time": "00:00:00", "end_time": "00:00:20"}
    assert anchor_segment(words, dict(segment)) is None


def test_anchor_caps_long_windows():
    words = make_words([("open", 10, 10.5), ("close", 900, 900.5)])
    segment = {"judul_ide": "Long", "start_phrase": "open", "end_phrase": "close",
               "start_time": "00:00:10", "end_time": "00:00:20"}
    anchored = anchor_segment(words, dict(segment), max_sec=30)
    start = anchored["keep_segments"][0]["start"]
    end = anchored["keep_segments"][-1]["end"]
    assert start == "00:00:10"
    assert end <= "00:00:40"


def test_anchor_keeps_a_moment_longer_than_a_minute():
    # A vlog story that needs 90 seconds must survive whole: the old 45s ceiling
    # cut it at the halfway sentence and lost the payoff.
    words = make_words([("intro", 0, 0.5), ("the", 10, 10.4), ("story", 11, 11.4),
                        ("ends.", 100, 100.4)])
    segment = {"judul_ide": "Story", "start_phrase": "the story", "end_phrase": "ends.",
               "start_time": "00:00:10", "end_time": "00:01:40"}
    anchored = anchor_segment(words, dict(segment))
    assert anchored is not None
    assert anchored["keep_segments"][0]["start"] == "00:00:10"
    assert anchored["keep_segments"][-1]["end"] == "00:01:40"
