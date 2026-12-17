from __future__ import annotations

from omniclip.subtitles import (
    CAPTION_MARGIN_V,
    GAMING_CAPTION_MARGIN_V,
    build_ass_content,
    cue_text_to_words,
    extract_words_from_transcript,
    group_words_into_dialogue_lines,
    milliseconds_to_ass_time,
    parse_json3_words,
    snap_boundaries,
)


def _words(count: int, step_ms: int = 500) -> list[dict]:
    return [{"text": f"kata{i}", "start_ms": i * step_ms, "end_ms": i * step_ms + 400} for i in range(count)]


def test_parse_json3_words() -> None:
    payload = {
        "events": [
            {"tStartMs": 1000, "segs": [{"utf8": "halo", "tOffsetMs": 0}, {"utf8": "dunia", "tOffsetMs": 200}]},
            {"tStartMs": 3000, "segs": [{"utf8": "\n"}]},
        ]
    }
    words = parse_json3_words(payload)
    assert [w["text"] for w in words] == ["halo", "dunia"]
    assert words[0]["start_ms"] == 1000
    assert words[1]["start_ms"] == 1200


def test_extract_words_from_vtt() -> None:
    vtt = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nhalo dunia\n\n"
        "00:00:04.000 --> 00:00:06.000\nini tes\n"
    )
    words = extract_words_from_transcript(vtt)
    assert [w["text"] for w in words] == ["halo", "dunia", "ini", "tes"]
    assert words[0]["start_ms"] == 1000


def test_snap_boundaries_snaps_to_nearest_words() -> None:
    words = _words(120, step_ms=500)
    snapped = snap_boundaries("00:00:10", "00:00:20", None, None, words)
    assert snapped["start_seconds"] <= 10.0
    assert snapped["end_seconds"] >= 20.0
    assert snapped["duration_seconds"] > 0
    assert snapped["start_time"].count(":") == 2


def test_snap_boundaries_handles_empty_transcript() -> None:
    snapped = snap_boundaries("00:00:10", "00:00:40")
    assert snapped["start_seconds"] == 9.7
    assert snapped["duration_seconds"] == 30.65


def test_snap_boundaries_repairs_hour_hallucination() -> None:
    words = _words(200, step_ms=500)
    snapped = snap_boundaries("02:00:05", "02:00:20", None, None, words)
    assert snapped["start_seconds"] < 100


def test_group_words_and_ass_output(tmp_path) -> None:
    words = _words(9)
    lines = group_words_into_dialogue_lines(words)
    assert 1 <= len(lines) <= 9
    ass = build_ass_content(lines, "DejaVu Sans", "Judul Klip", 30.0)
    assert "[Script Info]" in ass
    # Judul hanya tampil 3 detik pertama, bukan sepanjang klip.
    title_line = next(line for line in ass.splitlines() if line.startswith("Dialogue: 1,"))
    assert title_line.startswith("Dialogue: 1,0:00:00.00,0:00:03.00,"), title_line
    # Klip lebih pendek dari 3 detik: judul ikut sepanjang klip.
    short = build_ass_content(lines, "DejaVu Sans", "Judul Klip", 2.0)
    short_title = next(line for line in short.splitlines() if line.startswith("Dialogue: 1,"))
    assert short_title.startswith("Dialogue: 1,0:00:00.00,0:00:02.00,"), short_title
    # Judul pakai kotak oranye (BorderStyle 3) dengan teks hitam.
    assert "Style: Title,DejaVu Sans,64,&H00000000,&H0000D7FF,&H0000A5FF," in ass
    assert ",3,16,0,8," in ass
    assert ass.count("Dialogue: 0,") == len(lines)
    assert "KATA0" in ass


def test_vlog_captions_sit_under_the_footage() -> None:
    # Full-size footage ends near y=1144; a caption margin of 560 from the
    # bottom keeps a two-line block in the blur band right below it.
    assert CAPTION_MARGIN_V == 560
    lines = group_words_into_dialogue_lines(_words(4))
    ass = build_ass_content(lines, "DejaVu Sans", "Judul", 3.0,
                            caption_margin_v=CAPTION_MARGIN_V)
    style = next(line for line in ass.splitlines() if line.startswith("Style: Default"))
    fields = style.split(",")
    # MarginL, MarginR, MarginV, Encoding: 22 fields total. A wrong field count
    # squeezed captions into a column and pushed them off-centre.
    assert len(fields) == 23, fields
    assert fields[19:] == ["110", "110", str(CAPTION_MARGIN_V), "1"], fields[19:]
    assert fields[18] == "2", fields[18]
    # Gaming keeps the same style but lowers the caption into the blurred
    # strip between the camera band (ends at y=1000) and the 16:9 gameplay
    # picture (starts at y=1156).
    gaming = build_ass_content(lines, "DejaVu Sans", "Judul", 3.0,
                               caption_margin_v=GAMING_CAPTION_MARGIN_V)
    gstyle = next(line for line in gaming.splitlines() if line.startswith("Style: Default"))
    gfields = gstyle.split(",")
    assert gfields[19:] == ["110", "110", str(GAMING_CAPTION_MARGIN_V), "1"], gfields[19:]
    assert gfields[18] == "2", gfields[18]
    assert gfields[2:10] == fields[2:10], "gaming must keep the vlog caption style"
    assert GAMING_CAPTION_MARGIN_V == 780
    # A one-word cue often claims six seconds while the next cue already holds
    # the following sentence; the word must not be stretched over the whole cue.
    words = cue_text_to_words({"text": "man.", "start_ms": 1000, "end_ms": 7400})
    assert len(words) == 1
    assert words[0]["end_ms"] - words[0]["start_ms"] <= 600


def test_cue_words_are_weighted_by_length() -> None:
    words = cue_text_to_words({"text": "a remember", "start_ms": 0, "end_ms": 1600})
    short = words[0]["end_ms"] - words[0]["start_ms"]
    long = words[1]["end_ms"] - words[1]["start_ms"]
    assert short < long


def test_orphans_do_not_merge_across_a_pause() -> None:
    words = [
        {"text": "we", "start_ms": 0, "end_ms": 300},
        {"text": "tried", "start_ms": 300, "end_ms": 600},
        {"text": "animal", "start_ms": 600, "end_ms": 1200},
        {"text": "no", "start_ms": 12000, "end_ms": 12300},
        {"text": "no", "start_ms": 12300, "end_ms": 12600},
    ]
    lines = group_words_into_dialogue_lines(words)
    for line in lines:
        span = line["words"][-1]["end_ms"] - line["words"][0]["start_ms"]
        assert span < 6000, line


def test_ass_colour_change_is_animated_per_word() -> None:
    words = _words(3)
    ass = build_ass_content(group_words_into_dialogue_lines(words), "DejaVu Sans", None, 2.0)
    row = [line for line in ass.splitlines() if line.startswith("Dialogue: 0,")][0]
    assert row.count("\\t(") == 3
    assert "\\t(0,40," in row
    assert "\\t(1000,1040," in row


def test_stored_json_transcript_keeps_its_words() -> None:
    # The worker stores {"words": [...]}; parsing it as json3 silently dropped
    # every timing and the clip rendered without any caption.
    payload = '{"words": [{"text": "halo", "start_ms": 0, "end_ms": 400}], "language": "id"}'
    words = extract_words_from_transcript(payload)
    assert words == [{"text": "halo", "start_ms": 0, "end_ms": 400}]


def test_last_word_highlight_is_not_cut_off() -> None:
    # A word that starts just before the row ends must still get a visible
    # flip; clamping the row end to the next line used to swallow it.
    words = [
        {"text": "satu", "start_ms": 0, "end_ms": 300},
        {"text": "dua", "start_ms": 300, "end_ms": 500},
        {"text": "tiga", "start_ms": 1240, "end_ms": 1300},
    ]
    lines = [{"words": words}, {"words": [{"text": "empat", "start_ms": 1400, "end_ms": 1800}]}]
    ass = build_ass_content(lines, "DejaVu Sans", None, 2.0)
    row = [line for line in ass.splitlines() if line.startswith("Dialogue: 0,")][0]
    start = row.split(",")[1]
    end = row.split(",")[2]
    assert start == "0:00:00.00"
    # Ends after the flip at 1240ms but before the next row at 1400ms.
    assert end == "0:00:01.36", end
    assert "\\t(1240,1280," in row

