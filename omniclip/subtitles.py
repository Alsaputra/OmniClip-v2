"""Subtitle generation: boundary snapping, word grouping and ASS output.

Ported from App\\Services\\SubtitleGeneratorService (the ASS pipeline).
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from .cache import client as redis_client
from .config import SUBTITLE_DIR, TEMP_DIR, settings, ytdlp_proxy_args
from .utils import (
    clean_subtitle_text,
    extract_clean_words,
    milliseconds_to_ass_time,
    milliseconds_to_time_format,
    parse_time_to_milliseconds,
    run,
)

log = logging.getLogger("omniclip.subtitles")

HANGING_WORDS = {
    "seperti", "adalah", "karena", "kalau", "kalo", "yang", "dan", "tapi", "untuk",
    "jadi", "itu", "atau", "terus", "nah", "bahwa", "dengan",
}


# ---------------------------------------------------------------- transcript


def parse_json3_words(data: dict[str, Any]) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for event in data.get("events") or []:
        if not isinstance(event, dict):
            continue
        start = event.get("tStartMs")
        if start is None:
            continue
        segs = event.get("segs") or []
        for seg in segs:
            text = (seg.get("utf8") or "").strip()
            if not text or text == "\n":
                continue
            offset = int(seg.get("tOffsetMs") or 0)
            start_ms = int(start) + offset
            words.append({"text": text, "start_ms": start_ms, "end_ms": None})

    # json3 only carries a start offset per segment, so a word runs until the
    # next one begins. Giving every word a fixed 200ms made long words lose
    # their tail and pushed short ones past the next word.
    for index, word in enumerate(words):
        if index + 1 < len(words):
            following = int(words[index + 1]["start_ms"])
        else:
            following = int(word["start_ms"]) + 200
        word["end_ms"] = max(int(word["start_ms"]) + 40, following)
    return words


CUE_TIME_PATTERN = re.compile(
    r"(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})(.*)"
)


def iter_subtitle_cues(content: str) -> list[dict[str, Any]]:
    """Split a VTT/SRT file into cues with their real start/end timestamps.

    YouTube's ASR rolls text forward, so each cue repeats words that are
    already on screen. Only the newly appended part of a cue is kept,
    otherwise every word appears two or three times in the transcript.
    """
    cues: list[dict[str, Any]] = []
    previous_text = ""
    for block in re.split(r"\n\s*\n", content.replace("\r\n", "\n")):
        match = CUE_TIME_PATTERN.search(block)
        if not match:
            continue
        start_ms = parse_time_to_milliseconds(
            f"{match.group(1) or ''}{match.group(2)}:{match.group(3)}.{match.group(4)}"
        )
        end_ms = parse_time_to_milliseconds(
            f"{match.group(5) or ''}{match.group(6)}:{match.group(7)}.{match.group(8)}"
        )
        payload = " ".join(
            line.strip()
            for line in block.splitlines()
            if "-->" not in line and line.strip() and not line.strip().isdigit()
        )
        text = " ".join(clean_subtitle_text(payload).split())
        if text.startswith(">>"):
            text = text.lstrip(">").strip()
        if previous_text and previous_text in text:
            text = text.split(previous_text, 1)[1].strip()
        if text and text != ">>":
            previous_text = text
        if not text:
            continue
        cues.append({"text": text, "start_ms": start_ms, "end_ms": max(end_ms, start_ms + 1)})
    return cues


def cue_text_to_words(cue: dict[str, Any], floor_ms: int = 0) -> list[dict[str, Any]]:
    """Spread a cue's words across its duration, never before ``floor_ms``.

    YouTube's ASR cues overlap, so a later cue can start before the previous
    one ends. Spreading each cue independently put words out of order; starting
    each cue at the previous cue's end keeps the spoken order intact.

    Cue durations also lie: a one-word cue regularly claims six seconds while
    the next cue already carries the following sentence. Stretching a word over
    the full cue left captions frozen on screen for the whole lie, so the span
    is capped at a plausible reading speed and split by word length instead of
    evenly (an even split gave "a" the same time as "remember").
    """
    parts = [part for part in str(cue["text"]).split() if part]
    if not parts:
        return []
    start_ms = max(int(cue["start_ms"]), int(floor_ms))
    weights = [max(2, len(part) + 1) for part in parts]
    total = sum(weights)
    # ~75ms per character, floor 180ms: fast enough for real speech, short
    # enough that a bloated cue cannot pin a caption to the screen.
    plausible_ms = sum(max(180, 75 * weight) for weight in weights)
    claimed_ms = max(int(cue["end_ms"]) - start_ms, 0)
    span = max(min(claimed_ms or plausible_ms, plausible_ms), 120 * len(parts))
    words: list[dict[str, Any]] = []
    elapsed = 0
    for part, weight in zip(parts, weights):
        words.append({
            "text": part,
            "start_ms": start_ms + int(span * elapsed / total),
            "end_ms": start_ms + int(span * (elapsed + weight) / total),
        })
        elapsed += weight
    return words


def parse_vtt_or_srt_words(content: str) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    cursor = 0
    for cue in iter_subtitle_cues(content):
        cue_words = cue_text_to_words(cue, cursor)
        if cue_words:
            cursor = int(cue_words[-1]["end_ms"])
            words.extend(cue_words)
    return words


def extract_words_from_transcript(transcript: Any) -> list[dict[str, Any]]:
    """Accept json3 dicts, VTT/SRT strings, or an already-normalised word list."""
    if transcript is None:
        return []
    if isinstance(transcript, str):
        stripped = transcript.strip()
        if not stripped:
            return []
        if stripped.startswith("{") or stripped.startswith("["):
            # The worker stores ``{"words": [...]}`` in this column, so a
            # payload starting with "{" is not necessarily json3. Parsing the
            # JSON and letting the branches below decide kept those timings
            # alive; before this, every stored fallback transcript read as
            # "no words" and the clip rendered without captions.
            try:
                decoded = json.loads(stripped)
            except (json.JSONDecodeError, TypeError, ValueError):
                return []
            return extract_words_from_transcript(decoded)
        return parse_vtt_or_srt_words(stripped)
    if isinstance(transcript, list):
        out = []
        for item in transcript:
            if isinstance(item, dict) and "text" in item and "start_ms" in item:
                out.append({"text": str(item["text"]), "start_ms": int(item["start_ms"]), "end_ms": int(item["end_ms"])})
            elif isinstance(item, dict) and "text" in item and "start" in item:
                out.append({
                    "text": str(item["text"]),
                    "start_ms": parse_time_to_milliseconds(item["start"]),
                    "end_ms": parse_time_to_milliseconds(item.get("end", item["start"])),
                })
        return out
    if isinstance(transcript, dict):
        if "words" in transcript:
            return extract_words_from_transcript(transcript["words"])
        if "events" in transcript:
            return parse_json3_words(transcript)
    return []


def filter_and_offset_words(words: list[dict[str, Any]], clip_start_ms: int, clip_end_ms: int) -> list[dict[str, Any]]:
    out = []
    for word in words:
        start = int(word.get("start_ms", 0))
        end = int(word.get("end_ms", start))
        if end <= clip_start_ms or start >= clip_end_ms:
            continue
        clamped_start = max(start, clip_start_ms)
        clamped_end = min(end, clip_end_ms)
        if clamped_end <= clamped_start:
            continue
        out.append({
            "text": str(word.get("text", "")),
            "start_ms": clamped_start - clip_start_ms,
            "end_ms": clamped_end - clip_start_ms,
        })
    return out


# ------------------------------------------------------------------ snapping


def snap_boundaries(
    start_time: str,
    end_time: str,
    start_phrase: str | None = None,
    end_phrase: str | None = None,
    transcript: Any = None,
) -> dict[str, Any]:
    est_start = parse_time_to_milliseconds(start_time)
    est_end = parse_time_to_milliseconds(end_time)
    if est_end <= est_start:
        est_end = est_start + 30000

    words = extract_words_from_transcript(transcript) if transcript else []
    snapped_start = est_start
    snapped_end = est_end
    last_word_end = None

    if words:
        last_word_end = int(words[-1]["end_ms"])
        if est_start > last_word_end and est_start >= 3600000:
            reduced_start = est_start % 3600000
            reduced_end = est_end % 3600000
            if reduced_end <= reduced_start:
                reduced_end = reduced_start + (est_end - est_start)
            if reduced_start <= last_word_end:
                log.warning("snap: hour overflow %sms > %sms, adjusting", est_start, last_word_end)
                est_start = reduced_start
                est_end = min(reduced_end, last_word_end)
                snapped_start = est_start
                snapped_end = est_end

        clean_start = extract_clean_words(start_phrase) if start_phrase else []
        best_start_idx = None
        best_matches = 0
        if clean_start:
            window_min, window_max = max(0, est_start - 25000), est_start + 25000
            for index, word in enumerate(words):
                if word["start_ms"] < window_min or word["start_ms"] > window_max:
                    continue
                matches = 0
                for k, expected in enumerate(clean_start):
                    if index + k >= len(words):
                        break
                    candidate = re.sub(r"[^\w\s]", "", str(words[index + k]["text"]))
                    if candidate.lower() == expected:
                        matches += 1
                if matches > best_matches:
                    best_matches = matches
                    best_start_idx = index

        if best_start_idx is not None and best_matches >= min(2, len(clean_start)):
            snapped_start = int(words[best_start_idx]["start_ms"])
        else:
            snapped_start = int(min(words, key=lambda w: abs(int(w["start_ms"]) - est_start))["start_ms"])

        clean_end = extract_clean_words(end_phrase) if end_phrase else []
        best_end_idx = None
        best_end_matches = 0
        if clean_end:
            window_min, window_max = max(0, est_end - 25000), est_end + 25000
            for index, word in enumerate(words):
                if word["start_ms"] < window_min or word["start_ms"] > window_max:
                    continue
                matches = 0
                for k, expected in enumerate(clean_end):
                    if index + k >= len(words):
                        break
                    candidate = re.sub(r"[^\w\s]", "", str(words[index + k]["text"]))
                    if candidate.lower() == expected:
                        matches += 1
                if matches > best_end_matches:
                    best_end_matches = matches
                    best_end_idx = index + len(clean_end) - 1

        if best_end_idx is not None and best_end_matches >= min(2, len(clean_end)):
            snapped_end_idx = min(len(words) - 1, best_end_idx)
        else:
            snapped_end_idx = min(
                range(len(words)), key=lambda i: abs(int(words[i]["end_ms"]) - est_end)
            )

        max_end_ms = est_end + 4500
        max_clip_ms = max(65_000, settings.clip_max_seconds * 1000)
        while snapped_end_idx < len(words) - 1:
            if words[snapped_end_idx]["end_ms"] - snapped_start >= max_clip_ms:
                break
            if words[snapped_end_idx]["end_ms"] >= max_end_ms:
                break
            current = re.sub(r"[^\w\s]", "", str(words[snapped_end_idx]["text"])).lower()
            next_word = words[snapped_end_idx + 1]
            pause = int(next_word["start_ms"]) - int(words[snapped_end_idx]["end_ms"])
            is_hanging = current in HANGING_WORDS
            if is_hanging or pause < 400:
                if not is_hanging and pause >= 450:
                    break
                snapped_end_idx += 1
            else:
                break

        snapped_end = int(words[snapped_end_idx]["end_ms"])

    final_start = max(0, snapped_start - 300)
    final_end = snapped_end + 350

    if final_end <= final_start + 10000:
        target = max(15000, est_end - est_start)
        if last_word_end is not None and final_start >= last_word_end - 15000:
            final_start = max(0, final_end - target)
        else:
            final_start = est_start
            final_end = est_start + target

    return {
        "start_time": milliseconds_to_time_format(final_start),
        "end_time": milliseconds_to_time_format(final_end),
        "start_seconds": round(final_start / 1000, 3),
        "end_seconds": round(final_end / 1000, 3),
        "duration_seconds": round((final_end - final_start) / 1000, 3),
    }


# --------------------------------------------------------------- transcription


def is_word_coverage_too_low(words: list[dict[str, Any]]) -> bool:
    if not words:
        return True
    if len(words) < 4:
        return True
    total_ms = max(1, int(words[-1]["end_ms"]) - int(words[0]["start_ms"]))
    covered = sum(max(0, int(w["end_ms"]) - int(w["start_ms"])) for w in words)
    return covered / total_ms < 0.15


def is_hallucinated_transcription(words: list[dict[str, Any]]) -> bool:
    """Detect the repetition loops Whisper falls into on music and silence.

    With no clear speech, Whisper loops one phrase at a fixed interval — job 58
    produced "KAMU MENINGGAL" every 30 seconds for two minutes of audio. The
    words look confident and evenly spaced, so coverage checks pass, but the
    captions are pure invention that stop matching the voice.
    """
    if not words:
        return True
    texts = [clean_subtitle_text(str(w.get("text") or "")).lower().strip() for w in words]
    texts = [text for text in texts if text]
    if not texts:
        return True
    unique = len(set(texts))
    if len(texts) >= 8 and unique / len(texts) < 0.34:
        return True
    if len(texts) < 6:
        return False
    # The same handful of words repeated a long way apart, word for word.
    repeated = len(texts) - unique
    return repeated >= 4 and unique <= 3


def is_sparse_transcription(words: list[dict[str, Any]], duration_ms: int) -> bool:
    """Detect a partial transcription: a few lines spread over a silent audio track.

    Whisper keeps quiet about the parts it fails to hear instead of flagging
    them, so a noisy clip came back as 65 words with 28-second holes while
    people were talking the whole time. Every caption then sat at the wrong
    second. Coverage is measured against the clip length, not the span between
    the first and last word, because a looped phrase at 0s and 170s otherwise
    reports full coverage over empty audio.
    """
    if not words or duration_ms <= 0:
        return False
    covered = sum(max(0, int(w["end_ms"]) - int(w["start_ms"])) for w in words)
    if covered / duration_ms < 0.45:
        return True
    holes = [int(words[0]["start_ms"])]
    for earlier, later in zip(words, words[1:]):
        holes.append(max(0, int(later["start_ms"]) - int(earlier["end_ms"])))
    holes.append(max(0, duration_ms - int(words[-1]["end_ms"])))
    return max(holes) > 12000


CJK_PATTERN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
ID_STOPWORDS = {"yang", "dan", "itu", "aku", "saya", "kamu", "tidak", "untuk", "dengan", "ini", "apa", "bisa"}
EN_STOPWORDS = {"the", "and", "you", "that", "this", "what", "with", "have", "not", "for", "are", "was"}


def contains_cjk(words: list[dict[str, Any]]) -> bool:
    return any(CJK_PATTERN.search(str(word.get("text") or "")) for word in words)


def resolve_caption_font(font_name: str, words: list[dict[str, Any]]) -> str:
    """Chinese/Japanese captions need a font that actually has those glyphs.

    Montserrat renders CJK as empty boxes, so the font is swapped only when the
    text needs it.
    """
    if not contains_cjk(words):
        return font_name
    if shutil.which("fc-match"):
        result = run(["fc-match", "-f", "%{family}", "sans-serif:lang=zh"], timeout=10)
        family = (result.stdout or "").split(",")[0].strip()
        if result.returncode == 0 and family and "dejavu" not in family.lower():
            return family
    return "Droid Sans Fallback"



def detect_language(text: str) -> str | None:
    """Cheap language guess for the cases Whisper does not report one.

    Script detection is exact; for Latin text a stopword count separates
    Indonesian from English well enough to decide whether a translation is
    needed at all.
    """
    sample = (text or "").strip()
    if not sample:
        return None
    if CJK_PATTERN.search(sample):
        if re.search(r"[\u3040-\u30ff]", sample):
            return "ja"
        if re.search(r"[\uac00-\ud7af]", sample):
            return "ko"
        return "zh"
    words = set(re.findall(r"[a-z']+", sample.lower()))
    if not words:
        return None
    indo = len(words & ID_STOPWORDS)
    english = len(words & EN_STOPWORDS)
    if indo == english == 0:
        return None
    return "id" if indo > english else "en"



def transcribe_with_groq(audio_path: str | Path, api_key: str, language: str | None = None,
                         prompt_hint: str | None = None, temperature: float = 0.0) -> dict[str, Any]:
    path = Path(audio_path)
    if not path.is_file() or path.stat().st_size == 0:
        return {"words": [], "language": None}
    data = {
        "model": settings.groq_model,
        "response_format": "verbose_json",
        "timestamp_granularities[]": "word",
        # Greedy decoding. With the default sampling, the same clip could
        # transcribe correctly once and loop a single phrase the next time.
        "temperature": f"{max(0.0, float(temperature)):.1f}",
    }
    # ``language`` must be the language actually spoken. Passing the subtitle
    # language here made Whisper translate the audio (a Chinese podcast became
    # loose English prose) and the words stopped matching the voice.
    language = (language or "").strip().lower()
    if language and language not in {"auto", "multi"} and len(language) <= 5:
        data["language"] = language
    if prompt_hint:
        data["prompt"] = prompt_hint.strip()[:250]
    try:
        with path.open("rb") as handle:
            response = httpx.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files={"file": (path.name, handle, "audio/mpeg")},
                timeout=300,
            )
    except httpx.HTTPError as exc:
        log.error("groq transcription failed: %s", exc)
        return {"words": [], "language": None}

    if response.status_code >= 300:
        log.error("groq transcription failed (%s): %s", response.status_code, response.text[:300])
        return {"words": [], "language": None}

    payload = response.json()
    words = []
    for item in payload.get("words") or []:
        start = item.get("start")
        end = item.get("end")
        text = (item.get("word") or "").strip()
        if start is None or end is None or not text:
            continue
        start_ms = int(round(float(start) * 1000))
        end_ms = int(round(float(end) * 1000))
        words.append({"text": text, "start_ms": start_ms, "end_ms": max(end_ms, start_ms + 40)})
    return {"words": words, "language": payload.get("language")}


# Whisper processes audio in 30-second windows and, on a long clip with a
# silent stretch, sometimes stops hearing speech after the gap: job 76 (87 s)
# came back as 51 words with "Clip Dash ini adalah kekuasaan yang terbaik"
# hallucinated at 30 s and 60 s while the voice kept talking. The same audio
# cut into 20 s pieces transcribed correctly, so a rejected full-clip result
# is retried piece by piece.
TRANSCRIBE_CHUNK_SECONDS = 20.0


def _probe_duration_ms(audio_path: str | Path) -> int:
    """Read the audio length from ffmpeg's banner; 0 when it cannot be read."""
    try:
        result = run([settings.ffmpeg_bin, "-hide_banner", "-nostdin", "-i", str(audio_path)], timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 0
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr or "")
    if not match:
        return 0
    hours, minutes, seconds = match.groups()
    return int(round((int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * 1000))


def transcribe_in_chunks(audio_path: str | Path, api_key: str, language: str | None = None,
                         duration_ms: int = 0) -> dict[str, Any]:
    """Transcribe short consecutive windows and join them on one timeline.

    Each window carries the previous window's text as a prompt, which is what
    stopped Whisper from answering "Terima kasih telah menonton" for the
    piece that started in a pause. Windows that still come back as a loop are
    dropped instead of being merged into the captions.
    """
    path = Path(audio_path)
    total_ms = duration_ms or _probe_duration_ms(path)
    chunk_ms = int(TRANSCRIBE_CHUNK_SECONDS * 1000)
    if not path.is_file() or total_ms < chunk_ms:
        return {"words": [], "language": None}

    scratch = Path(tempfile.mkdtemp(prefix="transcribe-", dir=str(TEMP_DIR)))
    words: list[dict[str, Any]] = []
    detected: str | None = None
    prompt_hint: str | None = None
    try:
        offset_ms = 0
        while offset_ms < total_ms:
            length_ms = min(chunk_ms, total_ms - offset_ms)
            piece = scratch / f"chunk_{offset_ms // chunk_ms:03d}.mp3"
            cmd = [
                settings.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-ss", f"{offset_ms / 1000:.3f}", "-t", f"{length_ms / 1000:.3f}",
                "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", str(piece),
            ]
            try:
                result = run(cmd, timeout=120)
            except (OSError, subprocess.SubprocessError) as exc:
                log.warning("chunk split failed at %dms: %s", offset_ms, exc)
                result = None
            if result is None or result.returncode != 0 or not piece.is_file():
                log.warning("chunk split failed at %dms (%s)", offset_ms,
                            (getattr(result, "stderr", "") or "")[-200:])
                offset_ms += chunk_ms
                continue
            piece_result = transcribe_with_groq(piece, api_key, language, prompt_hint=prompt_hint)
            piece_words = piece_result.get("words") or []
            if piece_words and not is_hallucinated_transcription(piece_words):
                for word in piece_words:
                    words.append({
                        **word,
                        "start_ms": int(word["start_ms"]) + offset_ms,
                        "end_ms": int(word["end_ms"]) + offset_ms,
                    })
                prompt_hint = " ".join(str(word["text"]) for word in piece_words)[-200:]
                detected = detected or piece_result.get("language")
            offset_ms += chunk_ms
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {"words": words, "language": detected}


# ------------------------------------------------------------- ai subtitle edit

LANGUAGE_NAMES = {
    "id": "Indonesian",
    "en": "English",
    "ms": "Malay",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ar": "Arabic",
    "hi": "Hindi",
    "es": "Spanish",
    "pt": "Portuguese",
}


def language_name(code: str | None) -> str:
    base = (code or "").strip().lower().split("-")[0]
    return LANGUAGE_NAMES.get(base, "the spoken language")


def language_code(value: str | None) -> str | None:
    """Normalise what Whisper reports into a two-letter code.

    Groq answers with names (``"Indonesian"``, ``"chinese"``), while the rest of
    the pipeline speaks codes. Comparing the two made same-language clips take
    the translation path and re-time captions for no reason.
    """
    sample = (value or "").strip().lower().replace("_", "-")
    if not sample or sample in {"auto", "multi"}:
        return None
    base = sample.split("-")[0]
    for code, name in LANGUAGE_NAMES.items():
        if base == name.lower():
            return code
    if len(base) in (2, 3) and base.isalpha():
        return base
    return None


def _groq_chat(system_prompt: str, user_prompt: str, timeout: int = 90,
               json_mode: bool = True) -> str | None:
    """One Groq chat completion. Returns the raw text or None on any failure."""
    if not settings.groq_api_key:
        return None
    body: dict[str, Any] = {
        "model": settings.groq_chat_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    try:
        response = httpx.post(
            f"{settings.groq_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json=body,
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        log.warning("groq chat failed: %s", exc)
        return None
    if response.status_code >= 300:
        log.warning("groq chat failed (%s): %s", response.status_code, response.text[:200])
        return None
    try:
        return response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        log.warning("groq chat shape: %s", exc)
        return None


def _parse_json_payload(content: str | None) -> Any:
    if not content:
        return None
    match = re.search(r"\{.*\}|\[.*\]", content, re.DOTALL)
    try:
        return json.loads(match.group(0) if match else content)
    except (ValueError, TypeError):
        return None


def _aria_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.ariaseta_key}", "Content-Type": "application/json"}


def request_ariaseta_json(system_prompt: str, user_prompt: str, timeout: int = 30) -> Any:
    if not settings.ariaseta_key:
        return None
    body = {
        "model": settings.ariaseta_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    try:
        response = httpx.post(settings.ariaseta_base_url, headers=_aria_headers(), json=body, timeout=timeout)
        if response.status_code >= 300:
            log.warning("ariaseta request failed (%s)", response.status_code)
            return None
        return _parse_json_payload(response.json()["choices"][0]["message"]["content"])
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        log.warning("ariaseta json request failed: %s", exc)
        return None


def _chat_json(system_prompt: str, user_prompt: str, timeout: int = 90) -> Any:
    """Groq first, Ariaseta second. Both answer JSON."""
    payload = _parse_json_payload(_groq_chat(system_prompt, user_prompt, timeout=timeout))
    if payload is not None:
        return payload
    return request_ariaseta_json(system_prompt, user_prompt, timeout=min(timeout, 60))


def refine_words_with_groq(words: list[dict[str, Any]], context: str | None = None,
                           language: str | None = None) -> list[dict[str, Any]]:
    """Repair ASR spelling without moving a single timestamp.

    Only the text changes; a rewrite that returns a different item count is
    dropped because the timings would no longer line up with the voice.
    """
    if len(words) < 2:
        return words
    system = (
        "You are a subtitle editor. Fix speech-to-text mistakes in "
        f"{language_name(language)} using the surrounding context. Keep the exact same number "
        "of items and the same order. Never translate. Reply with JSON only: {\"words\": [\"...\"]}."
    )
    refined: list[dict[str, Any]] = []
    step = 60
    for start in range(0, len(words), step):
        chunk = words[start:start + step]
        texts = [w["text"] for w in chunk]
        user = f"Context: {context or 'short video clip'}\nWords: {json.dumps(texts, ensure_ascii=False)}"
        result = _chat_json(system, user, timeout=60)
        candidates = result.get("words") if isinstance(result, dict) else result
        if not isinstance(candidates, list) or len(candidates) != len(chunk):
            refined.extend(chunk)
            continue
        for original, replacement in zip(chunk, candidates):
            text = str(replacement).strip() or original["text"]
            refined.append({**original, "text": text})
    return refined


def refine_words_with_ariaseta(words: list[dict[str, Any]], context: str | None = None) -> list[dict[str, Any]]:
    return refine_words_with_groq(words, context)


# ------------------------------------------------------- translation of words

TRANSLATION_MAX_CHARS = 160
TRANSLATION_GAP_MS = 700

SENTENCE_END_PUNCT = (".", "?", "!", "。", "？", "！", "，", "、", ",")


def endswith_sentence_punct(text: str) -> bool:
    sample = str(text or "").strip()
    while sample and sample[-1] in "\"'”’)":
        sample = sample[:-1]
    return sample.endswith(SENTENCE_END_PUNCT)


def split_into_sentences(words: list[dict[str, Any]], max_chars: int = TRANSLATION_MAX_CHARS,
                         gap_ms: int = TRANSLATION_GAP_MS) -> list[list[dict[str, Any]]]:
    """Group ASR words into sentences, the unit a translation can be trusted on."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    length = 0
    for word in words:
        if current:
            gap = int(word["start_ms"]) - int(current[-1]["end_ms"])
            if gap >= gap_ms or length >= max_chars:
                groups.append(current)
                current, length = [], 0
        current.append(word)
        length += len(str(word["text"])) + 1
        if endswith_sentence_punct(word["text"]):
            groups.append(current)
            current, length = [], 0
    if current:
        groups.append(current)
    return groups


def _spoken_timeline(source_words: list[dict[str, Any]] | None,
                     start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """The stretches of a sentence that actually carry speech, in order.

    Silent gaps are dropped on purpose: a caption that keeps a word on screen
    through a three-second pause looks stuck, and the word that follows it then
    appears while the speaker is still quiet.
    """
    timeline: list[tuple[int, int]] = []
    for word in source_words or []:
        word_start = min(max(int(word.get("start_ms", start_ms)), start_ms), end_ms)
        word_end = min(max(int(word.get("end_ms", word_start)), word_start), end_ms)
        word_end = max(word_end, word_start + 60)
        if timeline and word_start <= timeline[-1][1] + 40:
            timeline[-1] = (timeline[-1][0], max(timeline[-1][1], word_end))
        else:
            timeline.append((word_start, word_end))
    return timeline


def _spread_translation(tokens: list[str], start_ms: int, end_ms: int,
                        sentence_end: bool = False,
                        source_words: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Give each translated word a slice of the original sentence window.

    A translation rarely has the same word count as the source, so cutting the
    window into equal (or length-weighted) pieces ignored how the sentence was
    delivered: "and then he" spoken in 200ms landed on top of the pause after
    it, and the caption ran ahead of the voice. The translated tokens are
    mapped onto the stretches the sentence actually occupies instead, so fast
    passages stay fast and pauses stay silent.
    """
    tokens = [token for token in tokens if str(token).strip()]
    start_ms, end_ms = int(start_ms), int(end_ms)
    if not tokens:
        return []

    timeline = _spoken_timeline(source_words, start_ms, end_ms)
    if timeline:
        durations = [end - begin for begin, end in timeline]
        span_ms = sum(durations) or 1
        count = len(tokens)
        # Translators change the word count, so whole words are divided between
        # the stretches the speaker is audible in, in proportion to how long
        # each lasts. A token may then never wait out a pause: it finishes with
        # the stretch it belongs to and the next one starts where the voice
        # resumes, which is what made captions run ahead of the audio.
        quotas = [round(count * duration / span_ms) for duration in durations]
        missing = count - sum(quotas)
        if missing > 0:
            order = sorted(range(len(quotas)), key=lambda i: durations[i], reverse=True)
            for index in order[:missing]:
                quotas[index] += 1
        elif missing < 0:
            order = sorted(range(len(quotas)), key=lambda i: durations[i])
            for index in order[:-missing]:
                quotas[index] -= 1
        shares = [max(2, len(token) + 1) for token in tokens]
        times: list[tuple[float, float]] = []
        position = 0
        for (begin, end), quota in zip(timeline, quotas):
            if quota <= 0:
                continue
            weights = shares[position:position + quota]
            total = sum(weights) or 1
            elapsed = 0
            for weight in weights:
                times.append((
                    begin + (end - begin) * elapsed / total,
                    begin + (end - begin) * (elapsed + weight) / total,
                ))
                elapsed += weight
            position += quota
        while position < len(tokens):
            times.append((float(timeline[-1][1] - 60), float(timeline[-1][1])))
            position += 1
    else:
        span = max(end_ms - start_ms, 200)
        weights = [max(2, len(token) + 1) for token in tokens]
        total = sum(weights) or 1
        elapsed = 0
        times = []
        for weight in weights:
            times.append((
                start_ms + span * elapsed / total,
                start_ms + span * (elapsed + weight) / total,
            ))
            elapsed += weight

    out: list[dict[str, Any]] = []
    for position, (token, (word_start, word_end)) in enumerate(zip(tokens, times)):
        entry = {
            "text": token,
            "start_ms": int(round(word_start)),
            "end_ms": int(round(max(word_end, word_start + 60))),
        }
        if sentence_end and position == len(tokens) - 1:
            entry["break_after"] = True
        out.append(entry)
    return out


def translate_words_with_groq(words: list[dict[str, Any]], target_language: str,
                              context: str | None = None) -> list[dict[str, Any]] | None:
    """Translate the transcript into ``target_language`` word by word.

    Whisper only transcribes faithfully; asking it to translate produced loose
    prose with timings that matched the model's imagination. Here the source
    words keep their own timings, each sentence is translated as a unit, and the
    translated words are spread across that sentence's real span, so captions
    stay locked to the voice instead of drifting.

    Returns None when nothing could be translated, so the caller can fall back
    to the spoken text instead of showing a half-translated clip.
    """
    if not words or not settings.subtitle_translate or not settings.groq_api_key:
        return None
    sentences = split_into_sentences(words)
    if not sentences:
        return None

    system = (
        "You translate subtitles. Translate each item into "
        f"{language_name(target_language)}. Keep the meaning, keep names and numbers, "
        "drop filler sounds. Answer with JSON only: {\"lines\": [\"...\"]} and return exactly "
        "one translated line per input line, in the same order."
    )
    translated: dict[int, str] = {}
    batch: list[int] = []
    batch_chars = 0

    def flush() -> None:
        nonlocal batch, batch_chars
        if not batch:
            return
        payload = [{"i": i, "text": " ".join(str(w["text"]) for w in sentences[i])} for i in batch]
        user = f"Context: {context or 'short video clip'}\nLines: {json.dumps(payload, ensure_ascii=False)}"
        result = _chat_json(system, user, timeout=120)
        lines = result.get("lines") if isinstance(result, dict) else result
        if isinstance(lines, list):
            for entry in lines:
                if isinstance(entry, dict) and "i" in entry:
                    translated[int(entry["i"])] = str(entry.get("text") or "").strip()
            if len(lines) == len(batch) and all(isinstance(x, str) for x in lines):
                for index, text in zip(batch, lines):
                    translated[index] = str(text).strip()
        batch, batch_chars = [], 0

    for index, sentence in enumerate(sentences):
        size = sum(len(str(w["text"])) + 1 for w in sentence)
        if batch_chars + size > 2400:
            flush()
        batch.append(index)
        batch_chars += size
    flush()

    out: list[dict[str, Any]] = []
    missing = 0
    for index, sentence in enumerate(sentences):
        text = translated.get(index, "").strip()
        tokens = [token for token in text.split() if token]
        if not tokens:
            missing += 1
            out.extend(sentence)
            continue
        out.extend(_spread_translation(
            tokens,
            int(sentence[0]["start_ms"]),
            int(sentence[-1]["end_ms"]),
            sentence_end=endswith_sentence_punct(sentence[-1]["text"]),
            source_words=sentence,
        ))
    if missing == len(sentences):
        return None
    if missing:
        log.warning("groq translation missed %s of %s sentences, kept the source", missing, len(sentences))
    return out


def adapt_words_to_language(words: list[dict[str, Any]], source_language: str | None,
                            target_language: str | None, title: str | None = None) -> list[dict[str, Any]]:
    """Turn transcribed words into captions in the language the viewer picked."""
    if not words:
        return words

    def polish(items: list[dict[str, Any]], language: str | None) -> list[dict[str, Any]]:
        if not settings.subtitle_ariaseta_editor:
            return items
        return refine_words_with_groq(items, title, language)

    target = (target_language or "").strip().lower().split("-")[0]
    source = language_code(source_language)
    if not target or target == "auto":
        return polish(words, source or None)
    if source and source == target:
        return polish(words, target)
    if not source and target in {"id", "en"}:
        # Unknown source: a short probe tells us whether any work is needed.
        detected = detect_language(" ".join(str(w["text"]) for w in words[:80]))
        if detected == target:
            return polish(words, target)
    translated = translate_words_with_groq(words, target, title or None)
    if not translated:
        return polish(words, source or None)
    return translated


# ------------------------------------------------------------- ass generation


def group_words_into_dialogue_lines(words: list[dict[str, Any]], target_language: str | None = None,
                                    max_words: int = 5, max_chars: int = 32, gap_ms: int = 600) -> list[dict[str, Any]]:
    """Pack words into caption lines, breaking at pauses and sentence ends.

    A single interjection such as "go." is not a line on its own: a break on
    punctuation only happens once the line already has two words, otherwise
    rapid-fire speech produced a string of 200ms flashes.
    """
    lines: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    for word in words:
        if current:
            gap = int(word["start_ms"]) - int(current[-1]["end_ms"])
            chars = sum(len(w["text"]) + 1 for w in current) + len(word["text"])
            ended = (current[-1].get("break_after") and len(current) >= 2) or gap >= gap_ms
            if ended or len(current) >= max_words or chars > max_chars:
                lines.append({"words": current})
                current = []
        current.append(word)
    if current:
        lines.append({"words": current})
    return _merge_orphan_lines(lines, max_chars=max_chars, gap_ms=gap_ms)


def _line_span_ms(line: dict[str, Any]) -> int:
    words = line["words"]
    return int(words[-1]["end_ms"]) - int(words[0]["start_ms"])


def _merge_orphan_lines(lines: list[dict[str, Any]], max_chars: int = 32,
                        gap_ms: int = 600) -> list[dict[str, Any]]:
    """Fold orphans and flashes into a neighbour, but never across a pause.

    Merging on duration alone glued a 480ms fragment to whatever came next,
    even when the speaker paused for ten seconds in between; that produced a
    caption that stayed on screen for the whole silence.
    """
    merged: list[dict[str, Any]] = []
    for line in lines:
        if merged:
            previous = merged[-1]["words"]
            gap = int(line["words"][0]["start_ms"]) - int(previous[-1]["end_ms"])
            size = (sum(len(w["text"]) + 1 for w in previous)
                    + sum(len(w["text"]) + 1 for w in line["words"]))
            fragment = len(line["words"]) == 1 or _line_span_ms(line) < 900
            if gap < gap_ms and fragment and size <= max_chars + 6:
                merged[-1] = {"words": previous + line["words"]}
                continue
        merged.append({"words": list(line["words"])})
    return _coalesce_flashes(merged, max_chars=max_chars)


def _coalesce_flashes(lines: list[dict[str, Any]], max_chars: int = 32,
                      flash_ms: int = 1000, max_words: int = 7) -> list[dict[str, Any]]:
    """Glue consecutive very short captions so the screen is not a strobe.

    Fast speech produced three or four 400ms lines in a row; a viewer cannot
    read those. Adjacent lines separated by almost no pause are shown together
    as long as the result still fits on two short rows.
    """
    stable: list[dict[str, Any]] = []
    for line in lines:
        if stable:
            last = stable[-1]["words"]
            gap = int(line["words"][0]["start_ms"]) - int(last[-1]["end_ms"])
            combined = last + line["words"]
            size = sum(len(w["text"]) + 1 for w in combined)
            if _line_span_ms(stable[-1]) < flash_ms and gap < 250 and len(combined) <= max_words \
                    and size <= max_chars + 8:
                stable[-1] = {"words": combined}
                continue
        stable.append({"words": list(line["words"])})
    return stable


def resolve_font_name() -> str:
    for name in ("Montserrat Bold", "Montserrat", "DejaVu Sans", "Arial"):
        if shutil.which("fc-match"):
            result = run(["fc-match", "-f", "%{family}", name], timeout=10)
            if result.returncode == 0 and name.split()[0].lower() in (result.stdout or "").lower():
                return name
    return "DejaVu Sans"


def _ass_escape(text: str) -> str:
    return text.replace("\\", "＼").replace("{", "(").replace("}", ")")


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},&H00FFFFFF,&H0000D7FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},2,2,110,110,{caption_margin},1
Style: Title,{font},64,&H00000000,&H0000D7FF,&H0000A5FF,&H80000000,-1,0,0,0,100,100,0,0,3,16,0,8,90,90,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

# The vlog layout puts full-size footage above the middle. A 16:9 source scaled
# to 1080 wide is 608 tall and sits at y=536..1144, so its bottom edge is close
# to the middle of the 1080x1920 frame. Captions are anchored to the bottom of
# the frame and grow upward, so a 560 margin keeps a two-line block at
# y=1180..1360: inside the blur band under the footage, clear of the picture.
CAPTION_MARGIN_V = 560

# The gaming layout stacks the streamer camera on top (y=0..1000) and the
# gameplay band below (y=1000..1920). The gameplay picture is 16:9 contained
# in that band (1080x608), so it starts at y=1157 and the strip y=1000..1157
# is the blurred fill. The captions sit down in that strip: a 780 margin puts
# a two-line block at y=996..1137 and a one-line block at y=1074..1137, inside
# the blur and clear of the gameplay picture.
GAMING_CAPTION_MARGIN_V = 780

# The title banner only stays for the opening hook: the first 3 seconds of the
# clip, capped by the clip length so a very short clip still shows it whole.
TITLE_VISIBLE_SECONDS = 3.0


def build_ass_content(lines: list[dict[str, Any]], font_name: str, title: str | None,
                      duration_sec: float | None, caption_margin_v: int = 430) -> str:
    cjk = any(contains_cjk(line.get("words") or []) for line in lines)
    # Chinese and Japanese captions pack more meaning per glyph, so they get a
    # smaller face and no spaces between words.
    header = ASS_HEADER.format(
        font=font_name,
        size=62 if cjk else 78,
        outline=6 if cjk else 5,
        caption_margin=caption_margin_v,
    )
    out = [header]
    if title and duration_sec and duration_sec > 0:
        title_end_ms = min(int(TITLE_VISIBLE_SECONDS * 1000), int(duration_sec * 1000))
        out.append(
            f"Dialogue: 1,{milliseconds_to_ass_time(0)},{milliseconds_to_ass_time(title_end_ms)},"
            f"Title,,0,0,0,,{_ass_escape(title)}"
        )
    separator = "" if cjk else " "
    # A caption that lives for 200ms is unreadable, so every line gets a floor
    # on screen. Held lines never run into the next one, but the floor must not
    # eat the last word: the highlight of a word starting 90ms before the line
    # ends used to be cut off before it could flip.
    min_visible_ms = 700
    word_visible_ms = 120
    for index, line in enumerate(lines):
        words = line["words"]
        if not words:
            continue
        start = int(words[0]["start_ms"])
        end = max(int(words[-1]["end_ms"]) + 60, start + min_visible_ms)
        following_line = lines[index + 1] if index + 1 < len(lines) else None
        if following_line and following_line.get("words"):
            following = int(following_line["words"][0]["start_ms"])
            if following > start:
                end = min(max(end, int(words[-1]["start_ms"]) + word_visible_ms), following)
        # Every word starts white and flips to yellow the moment it is spoken.
        # A single static highlight on the last word read as "no animation" and
        # made long lines impossible to follow.
        text_parts = []
        for word in words:
            delay = max(0, int(word["start_ms"]) - start)
            line_word = _ass_escape(str(word['text']).upper())
            text_parts.append(
                f"{{\\c&H00FFFFFF&\\t({delay},{delay + 40},\\c&H0000D7FF&)}}{line_word}"
            )
        text = separator.join(text_parts)
        out.append(
            f"Dialogue: 0,{milliseconds_to_ass_time(start)},{milliseconds_to_ass_time(end)},Default,,0,0,0,,{text}"
        )
    return "\n".join(out) + "\n"


def generate_ass_from_cut_audio(
    audio_path: str | Path,
    job_id: int,
    fallback_transcript: Any = None,
    clip_start_ms: int = 0,
    clip_end_ms: int = 0,
    title: str | None = None,
    duration_sec: float | None = None,
    content_type: str = "podcast",
    subtitle_language: str = "id",
) -> str | None:
    def transcribe(language: str | None) -> dict[str, Any]:
        return transcribe_with_groq(audio_path, settings.groq_api_key, language)

    clip_duration_ms = int(duration_sec * 1000) if duration_sec else max(0, clip_end_ms - clip_start_ms)

    def usable(result: dict[str, Any]) -> bool:
        words = result["words"]
        if not words or is_hallucinated_transcription(words):
            return False
        # A clip whose speech is mostly missing from the transcription would
        # show captions at the wrong seconds; treat that as a failed attempt
        # so the real transcript can take over.
        return not is_sparse_transcription(words, clip_duration_ms)

    def quality(result: dict[str, Any]) -> float:
        words = result["words"]
        if not words:
            return 0.0
        span = max(1, int(words[-1]["end_ms"]) - int(words[0]["start_ms"]))
        covered = sum(max(0, int(w["end_ms"]) - int(w["start_ms"])) for w in words)
        return covered / span

    words: list[dict[str, Any]] = []
    source_language: str | None = None
    audio_ready = bool(settings.groq_api_key) and Path(audio_path).is_file()

    requested_language = (settings.subtitle_source_language or "").strip() or None
    if audio_ready:
        # Transcribe the language that is actually spoken; the subtitles are
        # translated later. Sending the subtitle language here made Whisper
        # translate, and translated prose cannot carry word timings.
        result = transcribe(requested_language)
        if result["words"] and not usable(result):
            # A long clip with a pause can make Whisper "stop listening" after
            # the gap while still returning a few confident words. Re-cut the
            # audio into short windows before falling back to the transcript.
            chunked = transcribe_in_chunks(audio_path, settings.groq_api_key, requested_language, clip_duration_ms)
            if usable(chunked) and quality(chunked) > quality(result):
                log.info(
                    "whisper output for job %s looked incomplete (coverage %.2f); rescued with %ds chunks",
                    job_id, quality(result), int(TRANSCRIBE_CHUNK_SECONDS),
                )
                result = chunked
        # Left on auto-detect, Whisper sometimes loops one phrase or silently
        # drops most of a noisy clip and invents timings that drift from the
        # audio. When that is caught, the clip's own caption language is a safe
        # second guess before giving up. Silence is not a wrong guess, so an
        # empty result is never retried.
        if result["words"] and not usable(result) and requested_language is None:
            hint = (subtitle_language or "").strip()
            if hint and hint not in {"auto", "multi"}:
                retry = transcribe(hint)
                if usable(retry) and quality(retry) > quality(result):
                    log.info("whisper auto-detect looked wrong for job %s, retried with %s", job_id, hint)
                    result = retry
        words = result["words"] if usable(result) else []
        source_language = language_code(result["language"]) if words else None
        if not words:
            log.warning("whisper output rejected for job %s (coverage %.2f)", job_id, quality(result))

    if not words and fallback_transcript:
        all_words = extract_words_from_transcript(fallback_transcript)
        fallback_words = filter_and_offset_words(all_words, clip_start_ms, clip_end_ms)
        # Only take the transcript when it actually covers the clip; an empty or
        # partial caption track (a few cues for a five-hour VOD) is worse than
        # the sparse Whisper text it replaced.
        if fallback_words and not is_sparse_transcription(fallback_words, clip_duration_ms):
            words = fallback_words
            source_language = detect_language(" ".join(str(w["text"]) for w in words[:80]))
        else:
            log.warning("transcript fallback skipped for job %s (%s words)", job_id, len(fallback_words))

    if rec := _timing_source_override():
        if rec == "transcript" and fallback_transcript:
            all_words = extract_words_from_transcript(fallback_transcript)
            candidate = filter_and_offset_words(all_words, clip_start_ms, clip_end_ms)
            if candidate and not is_sparse_transcription(candidate, clip_duration_ms):
                words = candidate
                source_language = detect_language(" ".join(str(w["text"]) for w in words[:80]))

    if words:
        words = repair_word_timings(words)
        # Spell-fix in the spoken language, then translate to what was asked.
        words = adapt_words_to_language(words, source_language, subtitle_language, title)

    if not words:
        log.warning("no words available for ASS job %s", job_id)
        return None

    words = repair_word_timings(words)

    cleaned: list[dict[str, Any]] = []
    for word in words:
        raw_text = str(word["text"])
        text = re.sub(r"[^\w\s]", "", raw_text)
        text = " ".join(text.split()).strip()
        if text:
            cleaned.append({
                "text": text,
                "start_ms": int(word["start_ms"]),
                "end_ms": int(word["end_ms"]),
                # real punctuation marks the end of a spoken sentence; caption
                # lines should break there instead of every third word.
                "break_after": endswith_sentence_punct(raw_text) or bool(word.get("break_after")),
            })
    if not cleaned:
        return None

    if content_type.lower() == "gaming":
        cleaned = filter_gaming_words(cleaned, title)
        if not cleaned:
            return None

    lines = group_words_into_dialogue_lines(cleaned, subtitle_language)
    if not lines:
        return None

    if not duration_sec and clip_end_ms > clip_start_ms:
        duration_sec = (clip_end_ms - clip_start_ms) / 1000

    font_name = resolve_caption_font(resolve_font_name(), cleaned)
    content = build_ass_content(
        lines, font_name, title, duration_sec,
        caption_margin_v={
            "vlog": CAPTION_MARGIN_V,
            "gaming": GAMING_CAPTION_MARGIN_V,
        }.get((content_type or "").lower(), 430),
    )

    SUBTITLE_DIR.mkdir(parents=True, exist_ok=True)
    file_path = TEMP_DIR / f"clip_{job_id}.ass"
    file_path.write_text(content, encoding="utf-8")
    log.info("wrote ASS for job %s with %s dialogue lines", job_id, len(lines))
    return str(file_path)


def _timing_source_override() -> str | None:
    source = (settings.subtitle_timing_source or "").strip().lower()
    if source in {"transcript", "caption"}:
        return "transcript"
    return "whisper"


def repair_word_timings(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give every word its own slice of the time it actually occupies.

    Whisper's word timestamps overlap more than they look: on job 58 ``PES``
    (6000-6480ms) and ``ANJUR`` (5520-6480ms) shared one window, and the
    karaoke transform fired both highlights inside the same second while a
    third word got a 20ms flash. Sorting by start would fix the timings but
    scramble the sentence on screen, so the text order is kept and each run of
    overlapping words instead splits the union of their windows by weight.

    The result is monotonic, non-overlapping, and free of zero-length words —
    ``build_ass_content`` and the ``\\t`` transforms rely on all three.
    """
    items: list[dict[str, Any]] = []
    for word in words:
        start = int(word.get("start_ms") or 0)
        end = int(word.get("end_ms") or 0)
        items.append({**word, "start_ms": start, "end_ms": max(end, start + 40)})

    fixed: list[dict[str, Any]] = []
    index = 0
    while index < len(items):
        cluster = [items[index]]
        window_start = items[index]["start_ms"]
        window_end = items[index]["end_ms"]
        index += 1
        while index < len(items) and items[index]["start_ms"] < window_end:
            cluster.append(items[index])
            window_end = max(window_end, items[index]["end_ms"])
            index += 1

        if fixed:
            # Never start a word before the one it follows has finished.
            window_start = max(window_start, int(fixed[-1]["end_ms"]))
        window_end = max(window_end, window_start + 40 * len(cluster))

        weights = [max(int(word["end_ms"]) - int(word["start_ms"]), 40) for word in cluster]
        total = sum(weights)
        cursor = float(window_start)
        for position, (word, weight) in enumerate(zip(cluster, weights)):
            is_last = position == len(cluster) - 1
            share = (window_end - window_start) * weight / total
            start = int(round(cursor))
            end = int(round(window_end)) if is_last else int(round(cursor + share))
            fixed.append({**word, "start_ms": start, "end_ms": max(end, start + 40)})
            cursor += share

    return fixed


def filter_gaming_words(words: list[dict[str, Any]], _title: str | None = None) -> list[dict[str, Any]]:
    """Heuristic stand-in for the AI streamer filter: drop very short interjections."""
    kept = [w for w in words if len(w["text"]) > 1 or w["text"] in {"i", "a"}]
    return kept or words


# --------------------------------------------------------------- extraction


def _subtitle_language_order(preferred: str | None = None) -> list[str]:
    """Language codes from most to least preferred, base codes before variants.

    yt-dlp is told to fetch many languages; without an explicit order we could
    pick up a machine translation (e.g. ``en-hy``) instead of the spoken track.
    """
    base = (preferred or "").strip().lower()
    ordered: list[str] = []
    for code in ([base] if base else []) + ["en", "id"]:
        if code and code not in ordered:
            ordered.append(code)
    return ordered


def _subtitle_label(file: Path, prefix: str) -> str:
    """Language label yt-dlp wrote into a subtitle filename.

    yt-dlp names files ``<prefix>_<requested>.<actual>.<ext>``, e.g.
    ``subs_1_en.en.json3`` (ASR English), ``subs_1_en.en-orig.json3`` (original
    audio), ``subs_1_en.en-uYU-mmqFLq8.json3`` (uploaded manual track) or
    ``subs_1_en.id.json3`` (auto-translated Indonesian). Only the trailing
    ``<actual>`` part identifies the real track.
    """
    body = file.name.rsplit(".", 1)[0]
    if prefix and body.startswith(prefix + "_"):
        body = body[len(prefix) + 1:]
    return body.rsplit(".", 1)[-1]


def _subtitle_lang_of(file: Path, prefix: str) -> str:
    """Base language code (``en``, ``id``) embedded in a subtitle filename."""
    return _subtitle_label(file, prefix).split("-")[0].strip()


def _subtitle_rank(file: Path, prefix: str) -> int:
    """Lower is better: ASR first, then original audio, then manual uploads.

    Uploaded manual captions are often broken (one word per cue from a
    mistranslated track), while YouTube's ASR keeps real sentences.
    """
    label = _subtitle_label(file, prefix)
    if "-" not in label:
        return 0                                   # plain "en" ASR
    if label.endswith("-orig"):
        return 1                                   # ASR of original audio
    return 2                                       # manual "en-uYU-mmqFLq8"


def _subtitle_requested(file: Path, prefix: str) -> str:
    """Locale yt-dlp was asked for (the part before the actual track code)."""
    body = file.name.rsplit(".", 1)[0]
    if prefix and body.startswith(prefix + "_"):
        body = body[len(prefix) + 1:]
    parts = body.split(".")
    return parts[0].split("-")[0].strip() if len(parts) > 1 else ""


def _pick_subtitle_file(files: list[Path], preferred: str | None = None,
                        prefix: str = "") -> Path | None:
    """Choose the subtitle file for the most preferred language and best source."""
    buckets: dict[str, list[Path]] = {}
    for file in files:
        buckets.setdefault(_subtitle_lang_of(file, prefix), []).append(file)

    for code in _subtitle_language_order(preferred):
        matches = buckets.get(code)
        if matches:
            # Prefer the file that was requested *as* this language, then the
            # cleanest source (ASR over manual uploads).
            return sorted(
                matches,
                key=lambda f: (_subtitle_rank(f, prefix),
                               0 if _subtitle_requested(f, prefix) == code else 1,
                               f.name),
            )[0]
    return files[0] if files else None


def extract_subtitles_from_url(video_url: str, preferred_language: str | None = None) -> str | None:
    SUBTITLE_DIR.mkdir(parents=True, exist_ok=True)
    token = abs(hash(video_url + (preferred_language or "")))
    prefix = f"subs_{token}"
    template = str(SUBTITLE_DIR / f"{prefix}_%(language)s.%(ext)s")
    languages = ",".join(f"{code}.*" if code in ("en", "id") else code
                         for code in _subtitle_language_order(preferred_language))
    cmd = [
        settings.ytdlp_bin,
        *ytdlp_proxy_args(),
        "--remote-components", "ejs:github",
        "--retries", "1",
        "--socket-timeout", "20",
        "--write-auto-subs",
        "--write-subs",
        "--skip-download",
        # SRT keeps every cue of a 5h stream; the json3 variant YouTube serves
        # for long VODs covers only a fraction of the timeline.
        "--sub-format", "srt",
        # YouTube rate-limits one translated track (429) while the rest are
        # still served; without this the whole subtitle fetch fails over it.
        "--ignore-errors",
        "--sub-langs", languages,
        "-o", template,
        "--no-playlist",
        video_url,
    ]

    last_error = "no subtitle files written"
    for attempt in range(1, settings.ytdlp_subtitle_attempts + 1):
        for stale in SUBTITLE_DIR.glob(f"{prefix}_*"):
            stale.unlink(missing_ok=True)
        try:
            result = run(cmd, timeout=240)
        except subprocess.SubprocessError as exc:
            last_error = str(exc)
            log.warning("subtitle extraction attempt %s failed: %s", attempt, last_error[:200])
            continue

        files = [f for f in SUBTITLE_DIR.glob(f"{prefix}_*.srt")]
        files += [f for f in SUBTITLE_DIR.glob(f"{prefix}_*.vtt")]
        files += [f for f in SUBTITLE_DIR.glob(f"{prefix}_*.json3")]
        chosen = _pick_subtitle_file(files, preferred_language, prefix)
        if chosen is not None:
            content = chosen.read_text(encoding="utf-8", errors="replace")
            for leftover in SUBTITLE_DIR.glob(f"{prefix}_*"):
                leftover.unlink(missing_ok=True)
            return content

        output = (result.stderr or result.stdout or "").strip()
        last_error = output.splitlines()[-1] if output else last_error
        log.warning("subtitle extraction attempt %s/%s got no file: %s",
                    attempt, settings.ytdlp_subtitle_attempts, last_error[:200])

    log.error("subtitle extraction failed after %s attempts: %s",
              settings.ytdlp_subtitle_attempts, last_error[:300])
    return None
