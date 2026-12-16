"""Analysis job: transcript -> AI clip proposals -> video_jobs rows.

Ported from App\\Jobs\\AnalyzePodcastJob.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import cache, db, prompts, telegram, trends
from .config import CLIPS_DIR, TEMP_DIR, settings
from .providers import ProviderError, build_chain, call_with_fallback

if TYPE_CHECKING:
    from .providers import Provider
from .subtitles import (
    extract_subtitles_from_url,
    extract_words_from_transcript,
    iter_subtitle_cues,
    parse_vtt_or_srt_words,
    transcribe_with_groq,
)
from .utils import milliseconds_to_time_format, parse_time_to_milliseconds, run

log = logging.getLogger("omniclip.analyze")


def _extract_audio(video_path: Path) -> Path | None:
    audio_path = TEMP_DIR / f"analyze_{video_path.stem}.mp3"
    result = run(
        [
            settings.ffmpeg_bin, "-y", "-nostdin", "-i", str(video_path),
            "-vn", "-c:a", "libmp3lame", "-q:a", "3", str(audio_path),
        ],
        timeout=1800,
    )
    return audio_path if result.returncode == 0 and audio_path.is_file() else None


def fetch_transcript(video_url: str, preferred_language: str | None = None) -> tuple[str, Any]:
    """Return (plain text, raw subtitle payload)."""
    if Path(video_url).is_file():
        audio = _extract_audio(Path(video_url))
        if audio and settings.groq_api_key:
            result = transcribe_with_groq(audio, settings.groq_api_key)
            audio.unlink(missing_ok=True)
            words = result["words"]
            text = " ".join(word["text"] for word in words)
            return text, {"words": words, "language": result.get("language")}
        return "", None

    raw = extract_subtitles_from_url(video_url, preferred_language)
    if not raw:
        return "", None
    if isinstance(raw, str) and not raw.lstrip().startswith("{"):
        # VTT/SRT carry real cue timings and punctuation; cues give the prompt
        # readable sentences while the word list keeps accurate timings.
        cues = iter_subtitle_cues(raw)
        text = " ".join(cue["text"] for cue in cues)
        words = parse_vtt_or_srt_words(raw)
        return text, words
    words = extract_words_from_transcript(raw)
    text = " ".join(word["text"] for word in words)
    return text, words


def build_timestamped_transcript(words: list[dict[str, Any]], max_chars: int = 110) -> str:
    """Render words as `[HH:MM:SS] sentence` lines.

    The prompt asks for start_phrase/keep_segments timestamps; handing it a
    wall of text without times made the model invent them, and every keep
    window landed on unrelated dialogue.
    """
    lines: list[str] = []
    current: list[str] = []
    start_ms: int | None = None
    length = 0
    for word in words:
        text = str(word.get("text") or "").strip()
        if not text:
            continue
        if start_ms is None:
            start_ms = int(word["start_ms"])
        current.append(text)
        length += len(text) + 1
        ends_sentence = text.rstrip().endswith((".", "?", "!"))
        if length >= max_chars or ends_sentence:
            lines.append("%s %s" % (_clock(start_ms), " ".join(current)))
            current, start_ms, length = [], None, 0
    if current and start_ms is not None:
        lines.append("%s %s" % (_clock(start_ms), " ".join(current)))
    return "\n".join(lines)


def _clock(ms: int) -> str:
    seconds = max(0, int(ms)) // 1000
    return "%02d:%02d:%02d" % (seconds // 3600, seconds % 3600 // 60, seconds % 60)


def _normalise_word(text: Any) -> str:
    return re.sub(r"[^\w\s]", "", str(text or "")).lower().strip()


def _find_phrase(norms: list[str], phrase: Any, near_ms: int | None = None,
                 after_index: int = 0, times: list[int] | None = None) -> int:
    """Return the word index where `phrase` starts, or -1.

    When the phrase occurs more than once, the occurrence closest in time to
    the model's estimate wins.
    """
    target = [_normalise_word(part) for part in str(phrase or "").split()]
    target = [part for part in target if part]
    if not target or len(target) > len(norms):
        return -1
    hits: list[int] = []
    for index in range(after_index, len(norms) - len(target) + 1):
        if all(norms[index + k] == target[k] for k in range(len(target))):
            hits.append(index)
    if not hits:
        return -1
    if len(target) == 1 and len(hits) > 1:
        # A single common word proves nothing; require a unique match.
        return -1
    if len(hits) == 1 or near_ms is None:
        return hits[0]
    return min(hits, key=lambda index: abs(near_ms - int(times[index])))


def anchor_segment(words: list[dict[str, Any]], segment: dict[str, Any],
                   min_sec: int = 8, max_sec: int | None = None) -> dict[str, Any] | None:
    """Re-derive keep windows from the spoken phrases instead of model times.

    The model reliably quotes what was said but not when; anchoring the
    phrases to the real word timings turns "00:10:15" into the actual minute.
    Returns None when the quotes cannot be reconciled into one short window,
    which is how hallucinated segments get dropped instead of rendered.
    """
    if not words or not isinstance(segment, dict):
        return None
    max_sec = max_sec if max_sec is not None else settings.clip_max_seconds
    norms = [_normalise_word(word.get("text")) for word in words]
    times = [int(word["start_ms"]) for word in words]
    last_ms = int(words[-1]["end_ms"])
    start_index = _find_phrase(norms, segment.get("start_phrase"))
    if start_index < 0:
        return None
    start_ms = times[start_index]
    limit_ms = start_ms + max_sec * 1000

    end_index = -1
    target = [_normalise_word(part) for part in str(segment.get("end_phrase") or "").split()]
    target = [part for part in target if part]
    if len(target) >= 2:
        for index in range(start_index + 1, len(norms) - len(target) + 1):
            if times[index] > limit_ms:
                break
            if all(norms[index + k] == target[k] for k in range(len(target))):
                end_index = index
    if end_index > start_index:
        end_ms = int(words[min(end_index + 3, len(words) - 1)]["end_ms"])
    else:
        # No closer inside the window: a fixed window risks slicing mid
        # sentence, so back up to the last sentence end that still fits.
        end_ms = limit_ms
        floor_ms = start_ms + min_sec * 1000
        for index in range(len(words) - 1, start_index, -1):
            if times[index] > limit_ms:
                continue
            if times[index] < floor_ms:
                break
            if str(words[index].get("text") or "").rstrip().endswith((".", "?", "!")):
                end_ms = int(words[index]["end_ms"])
                break
    end_ms = min(end_ms, last_ms)
    if end_ms - start_ms < min_sec * 1000:
        end_ms = min(start_ms + min_sec * 1000, last_ms)
    segment["start_time"] = _clock(start_ms)
    segment["end_time"] = _clock(end_ms)
    segment["keep_segments"] = [{"start": _clock(start_ms), "end": _clock(end_ms)}]
    segment["body_start_time"] = _clock(start_ms)
    segment["body_end_time"] = _clock(end_ms)
    segment["hook_start_time"] = _clock(start_ms)
    segment["hook_end_time"] = _clock(min(start_ms + 2500, end_ms))
    # Teaser cuts must land inside the kept window; the model's own hook times
    # were guesses from the same invented clock.
    segment["hook_v2_segments"] = [{"start": _clock(start_ms), "end": _clock(min(start_ms + 2000, end_ms))}]
    return segment


def _analyze_chunks(chain: list["Provider"], system_prompt: str, chunk_list: list[str],
                    content_type: str, workers: int, retries: int,
                    cooldown: int = 60) -> tuple[list[tuple[int, str, str]], list[tuple[int, str]]]:
    """Analyze every chunk, retrying the failed ones after a cooldown.

    A failed chunk is nearly always a rate limit (Groq 429) or an upstream
    outage (9router 503, XXNX 522) that clears in a minute. One pass left whole
    transcript sections unanalyzed on 2026-12-15, so the failures get another
    round with a fresh provider chain instead of being dropped.
    """
    results: list[tuple[int, str, str]] = []
    failures: list[tuple[int, str]] = []
    pending = list(range(len(chunk_list)))

    rounds = max(0, retries) + 1
    for round_index in range(rounds):
        if not pending:
            break
        if round_index > 0:
            wait = cooldown * round_index
            log.info("retrying %s failed chunk(s) in %ss: %s", len(pending), wait,
                     ", ".join(str(index + 1) for index in sorted(pending)))
            time.sleep(wait)
        still_failed: list[tuple[int, str]] = []
        batch = pending
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(batch)))) as pool:
            def run_chunk(index: int) -> tuple[int, str, str]:
                user_prompt = prompts.build_user_prompt(
                    chunk_list[index], index, len(chunk_list), content_type
                )
                raw_text, label, _ = call_with_fallback(chain, system_prompt, user_prompt)
                return index, raw_text, label

            futures = {pool.submit(run_chunk, index): index for index in batch}
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results.append(future.result())
                except ProviderError as exc:
                    still_failed.append((index, str(exc)))
                    log.error("chunk %s/%s failed on round %s: %s",
                              index + 1, len(chunk_list), round_index + 1, exc)

        pending = [index for index, _ in still_failed]
        failures = still_failed

    return results, failures


def analyze(
    video_url: str,
    chat_id: str | None = None,
    content_type: str = "podcast",
    campaign_id: int | None = None,
    campaign_brief: str | None = None,
    campaign_rules: dict[str, Any] | None = None,
    subtitle_language: str = "id",
) -> list[int]:
    campaign_rules = campaign_rules or {}
    log.info("analyze start for %s", video_url)

    transcript_text, raw_words = fetch_transcript(video_url, subtitle_language)
    if not transcript_text.strip():
        match = re.search(r"(?:v=|/embed/|youtu\.be/|/v/|watch\?v=)([^#&?/]{11})", video_url)
        if match:
            cache.set(f"trend_attempted_{match.group(1)}", "1", ttl_seconds=6 * 3600)
        telegram.send_message(
            f"🚨 ERROR OMNICLIP 🚨\n\nProses: AnalyzePodcastJob\nVideo: {video_url}\n"
            "Detail: Subtitle/transkrip video tidak ditemukan atau tidak tersedia.",
            chat_id=chat_id,
        )
        return []

    chunks = prompts.chunk_transcript(
        build_timestamped_transcript(raw_words), settings.analysis_chunk_chars
    )
    system_prompt = prompts.build_system_prompt(content_type, campaign_rules, campaign_brief)
    chain = build_chain()
    if not chain:
        telegram.send_message(
            f"🚨 ERROR OMNICLIP 🚨\n\nTidak ada provider AI yang dikonfigurasi.\nVideo: {video_url}",
            chat_id=chat_id,
        )
        return []

    all_clips: list[dict[str, Any]] = []
    used_label = chain[0].label

    # Chunks are independent, so they run together. Sequentially a 10-chunk
    # transcript spent 15+ minutes in the fallbacks alone (OpenRouter needs ~95s
    # per chunk).
    workers = max(1, min(settings.analysis_concurrency, len(chunks)))
    results, failures = _analyze_chunks(
        chain, system_prompt, chunks, content_type, workers,
        settings.analysis_chunk_retries, settings.analysis_retry_cooldown,
    )

    for index, raw_text, label in sorted(results):
        used_label = label
        clips = prompts.parse_ai_response(raw_text)
        for clip in clips:
            if isinstance(clip, dict):
                clip["_chunk_index"] = index
                all_clips.append(clip)

    if failures:
        failed_chunks = ", ".join(str(index + 1) for index, _ in sorted(failures))
        telegram.send_message(
            f"⚠️ {len(failures)} dari {len(chunks)} bagian transkrip tetap gagal "
            f"setelah {settings.analysis_chunk_retries} percobaan ulang "
            f"(bagian {failed_chunks}). Hasil dari bagian lain tetap dipakai.\n"
            f"Detail terakhir: {failures[-1][1][:200]}\nVideo: {video_url}",
            chat_id=chat_id,
        )

    if not all_clips:
        telegram.send_message(
            f"🚨 ERROR OMNICLIP 🚨\n\nProses: AnalyzePodcastJob\nVideo: {video_url}\n"
            f"Detail: Tidak ditemukan segmen viral yang sesuai ({used_label}).",
            chat_id=chat_id,
        )
        return []

    def score(clip: dict[str, Any]) -> int:
        return int(clip.get("skor_hook") or clip.get("viral_score") or clip.get("viral_percentage") or 0)

    # Anchor before selecting: segments whose quotes are not in the transcript
    # get dropped, and picking the top five first would leave fewer clips.
    anchored_clips: list[dict[str, Any]] = []
    for clip in all_clips:
        anchored = anchor_segment(raw_words if isinstance(raw_words, list) else [], clip)
        if anchored is None:
            log.info("dropping segment %r: phrases not found in transcript", clip.get("judul_ide"))
            continue
        anchored_clips.append(anchored)
    if not anchored_clips:
        telegram.send_message(
            f"🚨 ERROR OMNICLIP 🚨\n\nProses: AnalyzePodcastJob\nVideo: {video_url}\n"
            f"Detail: Semua segmen hasil analisis tidak bisa dipetakan ke transkrip.",
            chat_id=chat_id,
        )
        return []
    all_clips = anchored_clips

    if (content_type or "podcast").lower() == "gaming" and len(chunks) > 1:
        first_chunk = [c for c in all_clips if c.get("_chunk_index") == 0]
        later = [c for c in all_clips if c.get("_chunk_index") != 0]
        first_chunk.sort(key=score, reverse=True)
        later.sort(key=score, reverse=True)
        segments = (first_chunk[:1] + later[:4]) if later else first_chunk[:5]
    else:
        all_clips.sort(key=score, reverse=True)
        segments = all_clips[:5]

    campaign_limit = None
    banned: list[str] = []
    if campaign_id is not None:
        campaign_limit = max(1, int(campaign_rules.get("clip_count", 3)))
        banned = [str(word).lower() for word in campaign_rules.get("banned_words", [])]
        segments = [segment for segment in segments if not prompts.segment_violates_banned_words(segment, banned)]

    max_sub_ms = None
    if isinstance(raw_words, list) and raw_words:
        max_sub_ms = int(raw_words[-1]["end_ms"])

    created: list[int] = []
    summary_lines: list[str] = []
    accepted_ranges: list[dict[str, float]] = []

    for segment in segments:
        if campaign_limit is not None and len(created) >= campaign_limit:
            break
        if not isinstance(segment, dict):
            continue

        title = segment.get("judul_ide") or segment.get("judul") or segment.get("title") or "Viral Segment"
        hook_text = segment.get("hook_text") or ""
        thumbnail = segment.get("teks_thumbnail") or ""
        start_phrase = (str(segment.get("start_phrase")).strip() if segment.get("start_phrase") else None)
        end_phrase = (str(segment.get("end_phrase")).strip() if segment.get("end_phrase") else None)
        caption_post = segment.get("caption_post") or segment.get("caption")
        hashtags = [str(tag).strip() for tag in (segment.get("hashtags") or []) if str(tag).strip()]
        hook_score = max(1, min(100, int(score(segment) or 85)))
        kategori = segment.get("kategori_emosi") or "Edukasi"
        emoji = segment.get("emoji_kategori")
        if not emoji:
            lowered = kategori.lower()
            if "lucu" in lowered or "komedi" in lowered:
                emoji = "🤣"
            elif "haru" in lowered or "inspiratif" in lowered:
                emoji = "🥺"
            elif "kejut" in lowered or "twist" in lowered:
                emoji = "🤯"
            elif "debat" in lowered or "konflik" in lowered:
                emoji = "⚔️"
            else:
                emoji = "🧠"

        analysis = segment.get("analisis_hook") if isinstance(segment.get("analisis_hook"), dict) else {}
        weakness = (
            analysis.get("kelemahan_utama")
            or segment.get("alasan_viral")
            or segment.get("alasan")
            or segment.get("reason")
            or "Perlu penguatan retensi awal"
        )
        hook_v2 = segment.get("hook_v2_segments") if isinstance(segment.get("hook_v2_segments"), list) else []
        keep_segments = prompts.sanitize_keep_segments(segment.get("keep_segments") or [])
        typography = segment.get("typography_highlights") or []

        first_keep_start = (
            str(keep_segments[0]["start"]) if keep_segments
            else str(segment.get("body_start_time") or segment.get("start_time") or segment.get("hook_start_time") or "00:00:00")
        )
        last_keep_end = (
            str(keep_segments[-1]["end"]) if keep_segments
            else str(segment.get("body_end_time") or segment.get("end_time") or "00:01:00")
        )
        first_hook_start = (
            str(hook_v2[0]["start"]) if hook_v2
            else str(segment.get("hook_start_time") or first_keep_start)
        )
        first_hook_end = str(hook_v2[0]["end"]) if hook_v2 else segment.get("hook_end_time")

        if max_sub_ms:
            first_keep_start = prompts.sanitize_timestamp_against_max(first_keep_start, max_sub_ms)
            last_keep_end = prompts.sanitize_timestamp_against_max(last_keep_end, max_sub_ms)
            first_hook_start = prompts.sanitize_timestamp_against_max(first_hook_start, max_sub_ms)
            if first_hook_end:
                first_hook_end = prompts.sanitize_timestamp_against_max(first_hook_end, max_sub_ms)

        if campaign_id is not None:
            first_keep_start, last_keep_end = prompts.apply_campaign_duration(
                first_keep_start,
                last_keep_end,
                max_sub_ms,
                raw_words if isinstance(raw_words, list) else [],
                int(campaign_rules.get("min_duration", 15)),
                int(campaign_rules.get("max_duration", 60)),
            )
            first_hook_start = first_keep_start
            keep_segments = prompts.constrain_keep_segments_to_window(
                keep_segments, first_keep_start, last_keep_end, max(1, int(campaign_rules.get("min_duration", 15)))
            )
            range_start = parse_time_to_milliseconds(first_keep_start) / 1000
            range_end = parse_time_to_milliseconds(last_keep_end) / 1000
            if prompts.ranges_overlap(accepted_ranges, range_start, range_end):
                continue
            accepted_ranges.append({"start": range_start, "end": range_end})

        job = db.create_video_job(
            campaign_id=campaign_id,
            video_url=video_url,
            title=title,
            content_type=content_type or "podcast",
            aspect_ratio=campaign_rules.get("aspect_ratio"),
            subtitle_language=subtitle_language,
            kategori_emosi=kategori,
            start_time=first_keep_start,
            end_time=last_keep_end,
            hook_start_time=first_hook_start,
            hook_end_time=first_hook_end,
            body_start_time=first_keep_start,
            body_end_time=last_keep_end,
            start_phrase=start_phrase,
            end_phrase=end_phrase,
            viral_percentage=hook_score,
            viral_score=hook_score,
            hook_v2_segments=hook_v2,
            keep_segments=keep_segments,
            typography_highlights=typography,
            transcript_json=raw_words,
            status="waiting_approval",
            viral_hooks_json={
                "kategori_emosi": kategori,
                "emoji_kategori": emoji,
                "judul_ide": title,
                "teks_thumbnail": thumbnail,
                "hook_text": hook_text,
                "start_phrase": start_phrase,
                "end_phrase": end_phrase,
                "caption_post": caption_post,
                "hashtags": hashtags,
                "skor_hook": hook_score,
                "viral_score": hook_score,
                "analisis_hook": analysis,
                "kelemahan_utama": weakness,
                "hook_v2_segments": hook_v2,
                "keep_segments": keep_segments,
                "typography_highlights": typography,
            },
        )
        created.append(int(job["id"]))
        summary_lines.append(
            f"{emoji} [{kategori}]\n"
            f"🎬 *Klip #{job['id']}: {title}*\n"
            f"🪝 *Skor Hook:* {hook_score}/100\n"
            + (f"💬 *Hook:* \"{hook_text}\"\n" if hook_text else "")
            + (f"🖼 *Thumbnail:* \"{thumbnail}\"\n" if thumbnail else "")
            + (f"📝 *Caption:* \"{caption_post}\"\n" if caption_post else "")
            + (f"🏷 *Tags:* {' '.join('#' + tag.lstrip('#') for tag in hashtags)}\n" if hashtags else "")
            + f"⏱ *Rentang:* {first_keep_start} - {last_keep_end}\n"
            f"💡 *Kelemahan:* {weakness}\n"
        )

    if not created:
        telegram.send_message(
            f"🚨 ERROR OMNICLIP 🚨\n\nProses: AnalyzePodcastJob\nVideo: {video_url}\n"
            "Detail: Tidak ada klip yang lolos seleksi.",
            chat_id=chat_id,
        )
        return []

    keyboard = [
        [
            {"text": f"🇮🇩 ID #{job_id}", "callback_data": f"render_{job_id}_id"},
            {"text": f"🇬🇧 EN #{job_id}", "callback_data": f"render_{job_id}_en"},
            {"text": f"🌐 Auto #{job_id}", "callback_data": f"render_{job_id}_auto"},
        ]
        for job_id in created
    ]
    header = {
        "gaming": "🎯 *HASIL ANALISIS GAMEPLAY GAMING*\n\n",
        "vlog": "🎯 *HASIL ANALISIS VIRAL VLOG*\n\n",
    }.get(content_type, "🎯 *HASIL ANALISIS VIRAL PODCAST*\n\n")
    # One message per clip. A single summary of five clips runs past Telegram's
    # length and formatting limits, and a rejection there loses the whole batch.
    delivered = 0
    intro = (
        header
        + f"OmniClip berhasil menemukan {len(created)} momen viral potensial:\n\n"
    )
    if telegram.send_message(intro, chat_id=chat_id):
        delivered += 1
    for index, job_id in enumerate(created):
        body = summary_lines[index].strip()
        if index == len(created) - 1:
            body += f"\n\n🤖 Analisis oleh: {used_label}\nPilih klip dan bahasa subtitle yang ingin dirender:"
        buttons = [row for row in keyboard if any(f"_{job_id}_" in item["callback_data"] for item in row)]
        if telegram.send_message(body, chat_id=chat_id, reply_markup={"inline_keyboard": buttons}):
            delivered += 1
    if delivered < len(created) + 1:
        log.error("analysis %s: %s of %s Telegram messages delivered",
                  video_url, delivered, len(created) + 1)
    return created


def dispatch_analyze(url: str, chat_id: str | None, mode: str) -> None:
    from .queue import enqueue

    enqueue("analyze", video_url=url, chat_id=chat_id, content_type=mode)
