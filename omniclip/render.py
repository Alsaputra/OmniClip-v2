"""Clip rendering: FFmpeg layout, keep-segment trimming, subtitle burn-in.

Ported from App\\Jobs\\ProcessVideoClip.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any

from . import db, telegram
from .config import CLIPS_DIR, settings, ffmpeg_proxy_env, ytdlp_proxy_args
from .drive import upload_clip
from .subtitles import generate_ass_from_cut_audio, snap_boundaries
from .utils import escape_ass_filter_path, parse_time_to_milliseconds, run

log = logging.getLogger("omniclip.render")


def build_filter_complex(content_type: str, ass_path: str | None, aspect_ratio: str,
                         limit_threads: bool = True) -> str:
    out_label = "[v_base]" if ass_path and Path(ass_path).is_file() else "[v]"
    if aspect_ratio not in {"9:16", "1:1", "16:9"}:
        aspect_ratio = "9:16"
    if aspect_ratio == "9:16":
        kind = (content_type or "podcast").lower()
        if kind == "gaming":
            # Two stacked bands in the order of the reference reel: the
            # streamer camera on top (1000 px, 52%) and the gameplay below it
            # (920 px, 48%). The camera is cropped out of the bottom-right of
            # the source and fills the top band. The gameplay keeps its whole
            # 16:9 frame (no crop, so HUD and in-game facecam stay visible)
            # over a blurred fill of the same band. Captions sit in the blurred
            # strip above the gameplay picture (GAMING_CAPTION_MARGIN_V in
            # subtitles.py).
            base = (
                "[0:v]crop=iw*0.24:ih*0.34:iw*0.76:ih*0.66,scale=1080:1000:"
                "force_original_aspect_ratio=increase,crop=1080:1000[top];"
                "[0:v]scale=1080:920:force_original_aspect_ratio=increase,"
                "crop=1080:920,boxblur=40:2,eq=brightness=-0.12[botbg];"
                "[0:v]scale=1080:920:force_original_aspect_ratio=decrease[botfg];"
                "[botbg][botfg]overlay=(W-w)/2:(H-h)/2[bot];"
                f"[top][bot]vstack=inputs=2,setsar=1{out_label}"
            )
        elif kind == "vlog":
            # Full-size video with blurred fill above and below. Captions sit in
            # that blur band right under the footage (CAPTION_MARGIN_V in
            # subtitles.py keeps them there). No opaque strip: the blur is the
            # caption background, so it stays transparent to the footage.
            base = (
                "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,"
                "crop=1080:1920,boxblur=40:2,eq=brightness=-0.12[bg];"
                "[0:v]scale=1080:-2:force_original_aspect_ratio=decrease[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2-120,setsar=1"
                f"{out_label}"
            )
        else:
            base = (
                "[0:v]scale=180:320:force_original_aspect_ratio=increase,crop=180:320,boxblur=5:1,"
                f"scale=1080:1920[bg];[0:v]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1{out_label}"
            )
    elif aspect_ratio == "1:1":
        base = f"[0:v]scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080,setsar=1{out_label}"
    else:
        base = f"[0:v]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1{out_label}"

    if ass_path and Path(ass_path).is_file():
        return f"{base};[v_base]ass={escape_ass_filter_path(ass_path)}[v]"
    return base


def build_keep_segments_filter(ranges: list[tuple[float, float]], include_audio: bool = True) -> str:
    parts = []
    for index, (start, end) in enumerate(ranges):
        parts.append(
            f"[0:v]trim=start={start:.3f}:end={end:.3f},setpts=PTS-STARTPTS,"
            f"scale=1080:1920:force_original_aspect_ratio=decrease,"
            f"pad=1080:1920:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v{index}]"
        )
        if include_audio:
            parts.append(f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[a{index}]")
    video_in = "".join(f"[v{i}]" for i in range(len(ranges)))
    parts.append(f"{video_in}concat=n={len(ranges)}:v=1:a=0[vout]")
    if include_audio:
        audio_in = "".join(f"[a{i}]" for i in range(len(ranges)))
        parts.append(f"{audio_in}concat=n={len(ranges)}:v=0:a=1[aout]")
    return ";".join(parts)


def has_audio_stream(path: Path) -> bool:
    result = run(
        [
            settings.ffprobe_bin, "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "csv=p=0", str(path),
        ],
        timeout=120,
    )
    return bool((result.stdout or "").strip())


def probe_media(path: Path) -> dict[str, float]:
    """Longest video and audio duration in a file, by stream type."""
    result = run(
        [
            settings.ffprobe_bin, "-v", "error",
            "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0", str(path),
        ],
        timeout=120,
    )
    media = {"video_s": 0.0, "audio_s": 0.0}
    for line in (result.stdout or "").strip().splitlines():
        kind, _, raw = line.partition(",")
        if kind not in {"video", "audio"} or not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        key = f"{kind}_s"
        media[key] = max(media[key], value)
    return media


def audio_is_truncated(path: Path) -> bool:
    """True when a file has an audio stream that stops well before the video.

    yt-dlp's section download on a long live video came back with the full
    178 s of picture but only 110.8 s of sound, and because ``-map 0:a?``
    tolerates a short track, the renderer happily produced a clip whose last
    minute was silent. Sources that carry no audio at all are not the problem
    here, so the stream has to exist before it can be called truncated.
    """
    if not path.is_file() or not has_audio_stream(path):
        return False
    media = probe_media(path)
    return media["video_s"] > 2 and media["audio_s"] < media["video_s"] - 2


def _ffmpeg() -> list[str]:
    return [settings.ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-nostdin"]


def _hardware_guards() -> list[str]:
    """Single-thread ffmpeg calls, because the VPS has 2 vCPUs."""
    return ["-threads", "1", "-filter_threads", "1"]


def resolve_keep_ranges(keep_segments: Any, clip_start: float, clip_end: float) -> list[tuple[float, float]]:
    if not isinstance(keep_segments, list) or not keep_segments:
        return []
    duration = clip_end - clip_start
    if duration <= 0:
        return []
    ranges: list[tuple[float, float]] = []
    for segment in keep_segments:
        if not isinstance(segment, dict):
            continue
        start = segment.get("start", segment.get("start_time"))
        end = segment.get("end", segment.get("end_time"))
        if start is None or end is None:
            continue
        start_sec = max(parse_time_to_milliseconds(str(start)) / 1000, clip_start)
        end_sec = min(parse_time_to_milliseconds(str(end)) / 1000, clip_end)
        if end_sec - start_sec < 0.5:
            continue
        ranges.append((start_sec - clip_start, end_sec - clip_start))
    if not ranges:
        return []
    ranges.sort(key=lambda item: item[0])
    merged: list[tuple[float, float]] = []
    for item in ranges:
        if merged and item[0] < merged[-1][1]:
            continue
        merged.append(item)
    kept = sum(end - start for start, end in merged)
    if len(merged) == 1 and abs(kept - duration) < 0.75:
        return []
    return merged


def remap_words_for_ranges(words: list[dict[str, Any]], ranges: list[tuple[float, float]],
                           clip_start: float) -> list[dict[str, Any]]:
    remapped: list[dict[str, Any]] = []
    offset_ms = 0.0
    for range_start, range_end in ranges:
        start_ms = (range_start + clip_start) * 1000
        end_ms = (range_end + clip_start) * 1000
        for word in words:
            word_start = float(word.get("start_ms", 0))
            word_end = float(word.get("end_ms", 0))
            if word_end <= start_ms or word_start >= end_ms:
                continue
            clamped_start = max(word_start, start_ms)
            clamped_end = min(word_end, end_ms)
            if clamped_end <= clamped_start:
                continue
            remapped.append({
                "text": str(word.get("text", "")),
                "start_ms": int(round(clamped_start - start_ms + offset_ms)),
                "end_ms": int(round(clamped_end - start_ms + offset_ms)),
            })
        offset_ms += end_ms - start_ms
    return remapped


def build_caption(job: dict[str, Any], snapped_start: str, snapped_end: str, duration: float,
                  clip_start: float) -> str:
    hooks = job.get("viral_hooks_json") or {}
    title = job.get("title") or f"Klip #{job['id']}"
    caption_post = hooks.get("caption_post") or hooks.get("caption")
    tags = job.get("typography_highlights") or hooks.get("hashtags") or []

    parts = [f"🎬 {title}"]
    if caption_post:
        parts.append(f"📝 {caption_post}")
    if isinstance(tags, list) and tags:
        tag_text = " ".join(
            f"#{str(tag).strip().lstrip('#')}" for tag in tags if str(tag).strip()
        )
        if tag_text:
            parts.append(tag_text)

    meta = []
    if job.get("kategori_emosi"):
        emoji = hooks.get("emoji_kategori", "🔥")
        meta.append(f"{emoji} {job['kategori_emosi']}")
    score = job.get("viral_score") or hooks.get("skor_hook")
    if score:
        meta.append(f"⭐ Skor AI {score}/100")
    meta.append(f"⏱ {int(round(duration))}s ({snapped_start} - {snapped_end})")
    parts.append(" · ".join(meta))

    source = job.get("video_url") or ""
    if "youtube.com" in source:
        parts.append(f"🔗 {source}&t={int(clip_start)}s")

    caption = "\n\n".join(parts)
    return caption[:1020] + "..." if len(caption) > 1024 else caption


def compress_to_fit(input_path: Path, max_bytes: int, duration: float) -> Path | None:
    if not input_path.is_file():
        return None
    duration = max(1.0, duration)
    target_bytes = int(max_bytes * 0.9)
    total_kbps = int(target_bytes * 8 / duration / 1000)
    audio_kbps = 64 if total_kbps < 700 else 96
    video_kbps = max(150, total_kbps - audio_kbps - 32)
    output = input_path.with_name(input_path.stem + "_compact.mp4")

    attempts = [
        ("scale=-2:'min(1280,ih)'", video_kbps, audio_kbps),
        ("scale=-2:'min(720,ih)'", max(100, int(video_kbps * 0.6)), audio_kbps),
        ("scale=-2:'min(480,ih)'", max(60, int(video_kbps * 0.35)), min(audio_kbps, 48)),
    ]
    for scale, vkbps, akbps in attempts:
        cmd = [
            *_ffmpeg(), "-y", *_hardware_guards(),
            "-i", str(input_path),
            "-vf", scale,
            "-c:v", "libx264", "-preset", "veryfast",
            "-b:v", f"{vkbps}k", "-maxrate", f"{int(vkbps * 1.15)}k", "-bufsize", f"{vkbps * 2}k",
            "-c:a", "aac", "-b:a", f"{akbps}k",
            "-movflags", "+faststart",
            str(output),
        ]
        result = run(cmd, timeout=1800)
        if result.returncode != 0:
            log.warning("compression pass failed: %s", (result.stderr or "")[-400:])
            return None
        if output.stat().st_size <= max_bytes:
            break

    if not output.is_file() or output.stat().st_size == 0:
        return None
    size = output.stat().st_size
    if size > max_bytes:
        # Every pass still overshot, so this file cannot be uploaded. Hand back
        # None instead of a too-large clip: sending it would fail anyway and
        # hide the reason.
        log.warning(
            "compression left %d bytes, still above the %d byte limit; giving up",
            size, max_bytes,
        )
        output.unlink(missing_ok=True)
        return None
    return output


FORMATS = ["bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best",
           "bestvideo+bestaudio/best"]

# A sectioned download of this live VOD hands back the whole picture but only
# about 100 s of sound: a 186 s window arrived with 95.7 s of audio, a 150 s
# window with 103.8 s, while 60 s and 90 s windows were exact. Section down to
# 60 s and join the pieces, which keeps both streams line for line.
CHUNK_SECONDS = 60.0


def _section_windows(start: float, end: float, chunk: float = CHUNK_SECONDS) -> list[tuple[float, float]]:
    """Split the requested window into section downloads that stay intact."""
    windows: list[tuple[float, float]] = []
    cursor = start
    while cursor < end - 0.05:
        stop = min(end, cursor + chunk)
        windows.append((round(cursor, 3), round(stop, 3)))
        cursor = stop
    return windows or [(round(start, 3), round(end, 3))]


def _download_section(base: list[str], source: str, target: Path,
                      start: float, end: float) -> str:
    """Download one window in a single yt-dlp call. Empty string means success.

    The WARP proxy on this host answers 502 on roughly two of five tries and
    yt-dlp gives up instead of restarting, so the retry lives out here.
    """
    label = f"{start:.3f}-{end:.3f}"
    worst = ""
    for attempt in range(1, settings.ytdlp_download_attempts + 1):
        for fmt in FORMATS:
            target.unlink(missing_ok=True)
            result = run(
                [*base, "-f", fmt, "-o", str(target), "--download-sections", f"*{label}", source],
                timeout=1200,
                env=ffmpeg_proxy_env(),
            )
            if result.returncode == 0 and target.is_file() and target.stat().st_size > 0:
                if not audio_is_truncated(target):
                    return ""
                # Accepting a half-silent window is how job 58 ended up with a
                # minute of silent picture, so retry instead.
                worst = "section download returned truncated audio"
                log.warning("section %s came back with truncated audio (try %s)", label, attempt)
                continue
            worst = (result.stderr or result.stdout or worst or "yt-dlp download failed")[-500:]
            log.warning("section %s attempt %s failed: %s", label, attempt,
                        worst.strip().splitlines()[-1] if worst.strip() else "?")
    return worst or "yt-dlp download failed"


def _concat_media(parts: list[Path], target: Path) -> bool:
    """Join section downloads losslessly, in order, then drop the pieces."""
    listing = target.with_name(f"{target.stem}_concat.txt")
    try:
        listing.write_text("".join(f"file '{part}'\n" for part in parts), encoding="utf-8")
        result = run(
            [settings.ffmpeg_bin, "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(target)],
            timeout=1800,
        )
        if result.returncode != 0:
            log.warning("joining the source sections failed: %s", (result.stderr or "")[-400:])
        return target.is_file() and target.stat().st_size > 0
    finally:
        listing.unlink(missing_ok=True)
        for part in parts:
            part.unlink(missing_ok=True)


def _fetch_source(source: str, raw_path: Path, fast_seek: float,
                  buffer_end: float) -> tuple[Path | None, bool]:
    """Download the clip window in intact sections; fall back to a full download.

    Returns the input file and whether the whole video was downloaded (in which
    case the caller seeks with the absolute clip start instead of the section
    offset).
    """
    ffmpeg_location = str(Path(settings.ffmpeg_bin).parent) if "/" in settings.ffmpeg_bin else "ffmpeg"
    base = [settings.ytdlp_bin, *ytdlp_proxy_args(), "--remote-components", "ejs:github",
            "--force-ipv4", "--retries", "3", "--socket-timeout", "20",
            "--ffmpeg-location", ffmpeg_location, "--force-overwrites"]
    windows = _section_windows(fast_seek, buffer_end)
    parts = [raw_path] if len(windows) == 1 else [
        raw_path.with_name(f"{raw_path.stem}_part{index}{raw_path.suffix}")
        for index in range(len(windows))
    ]
    failure = ""

    for part, (start, end) in zip(parts, windows):
        failure = _download_section(base, source, part, start, end)
        if failure:
            break
    else:
        if len(parts) == 1:
            log.info("source fetched as one section (%.0fs)", windows[0][1] - windows[0][0])
            return raw_path, False
        if _concat_media(parts, raw_path):
            log.info("source fetched as %s sections", len(parts))
            return raw_path, False
        failure = "could not join the downloaded sections"

    for part in parts:
        part.unlink(missing_ok=True)
    log.warning("section download failed (%s), trying one full download",
                failure.strip().splitlines()[-1] if failure.strip() else "?")

    # Last resort: one plain download without the section seek, cut later.
    raw_path.unlink(missing_ok=True)
    cmd = [*base, "-f", FORMATS[0], "-o", str(raw_path), source]
    result = run(cmd, timeout=1800, env=ffmpeg_proxy_env())
    if result.returncode == 0 and raw_path.is_file() and raw_path.stat().st_size > 0:
        if audio_is_truncated(raw_path):
            raise RuntimeError("source download returned truncated audio")
        log.info("source fetched with a full download")
        return raw_path, True
    worst = (result.stderr or result.stdout or failure or "yt-dlp download failed")[-500:]
    raise RuntimeError(worst)


def _local_source(source: str) -> Path | None:
    """A path on disk, or None when the job points at a URL.

    ``Path("https://...").is_file()`` reaches into the working directory (and
    raises when that directory is not readable), so anything with a scheme is
    left to yt-dlp.
    """
    if not source or "://" in source:
        return None
    try:
        path = Path(source)
        return path if path.is_file() else None
    except OSError:
        return None


def render_clip(job_id: int, chat_id: str | None = None) -> dict[str, Any] | None:
    job = db.get_video_job(job_id)
    if not job:
        log.error("render_clip: job %s not found", job_id)
        return None

    db.update_video_job(job_id, status="processing")
    start_time = job.get("body_start_time") or job.get("start_time") or job.get("hook_start_time") or "00:00:00"
    end_time = job.get("body_end_time") or job.get("end_time") or "00:01:00"
    content_type = job.get("content_type") or "podcast"
    aspect_ratio = job.get("aspect_ratio") or "9:16"
    subtitle_language = job.get("subtitle_language") or "id"

    snapped = snap_boundaries(
        start_time, end_time, job.get("start_phrase"), job.get("end_phrase"), job.get("transcript_json")
    )
    clip_start = snapped["start_seconds"]
    clip_end = snapped["end_seconds"]
    duration = snapped["duration_seconds"]

    keep_ranges = resolve_keep_ranges(job.get("keep_segments"), clip_start, clip_end)
    rendered_duration = duration
    subtitle_start_ms = int(round(clip_start * 1000))
    subtitle_end_ms = int(round(clip_end * 1000))
    subtitle_transcript = job.get("transcript_json")

    if keep_ranges:
        rendered_duration = round(sum(end - start for start, end in keep_ranges), 3)
        from .subtitles import extract_words_from_transcript

        words = extract_words_from_transcript(subtitle_transcript)
        remapped = remap_words_for_ranges(words, keep_ranges, clip_start)
        subtitle_transcript = remapped or None
        subtitle_start_ms = 0
        subtitle_end_ms = int(round(rendered_duration * 1000))

    fast_seek = max(0.0, clip_start - 2.0)
    buffer_end = clip_end + 2.0
    accurate_offset = clip_start - fast_seek

    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = CLIPS_DIR / f"clip_{job_id}.mp4"
    relative_output = f"clips/clip_{job_id}.mp4"
    raw_path = CLIPS_DIR / f"temp_raw_{job_id}.mp4"
    cut_path = CLIPS_DIR / f"temp_cut_{job_id}.mp4"
    audio_path = CLIPS_DIR / f"temp_cut_{job_id}.mp3"
    kept_path = CLIPS_DIR / f"temp_kept_{job_id}.mp4"
    ass_path: str | None = None
    input_path: Path | None = None

    try:
        source = job.get("video_url") or ""
        local_source = _local_source(source)
        if local_source:
            input_path = local_source
            accurate_offset = clip_start
        else:
            input_path, full_download = _fetch_source(source, raw_path, fast_seek, buffer_end)
            if full_download:
                accurate_offset = clip_start
        if not input_path or not input_path.is_file():
            raise RuntimeError(f"File video mentah tidak ditemukan untuk job {job_id}")

        stage1 = [
            *_ffmpeg(), "-y", *_hardware_guards(),
            "-ss", f"{accurate_offset:.3f}",
            "-i", str(input_path),
            "-t", f"{duration:.3f}",
            "-filter_complex", build_filter_complex(content_type, None, aspect_ratio),
            "-map", "[v]", "-map", "0:a?",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            str(cut_path),
        ]
        result = run(stage1, timeout=1800)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or "ffmpeg stage 1 failed")[-500:])
        # A window that asked for N seconds must not come back with half the
        # audio. Job 58 rendered 178s of video backed by 110.8s of sound, so the
        # last minute of captions had nothing to line up with; nine clips in
        # data/clips carry the same defect. Failing loudly here beats shipping a
        # clip whose subtitles drift by 60 seconds.
        if audio_is_truncated(cut_path):
            media = probe_media(cut_path)
            raise RuntimeError(
                f"render audio is {media['audio_s']:.1f}s but video is {media['video_s']:.1f}s "
                f"(job {job_id}, window {duration:.1f}s)"
            )

        if keep_ranges:
            audio_ok = has_audio_stream(cut_path)
            keep_cmd = [
                *_ffmpeg(), "-y", *_hardware_guards(),
                "-i", str(cut_path),
                "-filter_complex", build_keep_segments_filter(keep_ranges, include_audio=audio_ok),
                "-map", "[vout]",
            ]
            if audio_ok:
                keep_cmd += ["-map", "[aout]"]
            keep_cmd += [
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
            ]
            if audio_ok:
                keep_cmd += ["-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
            keep_cmd.append(str(kept_path))
            keep_result = run(keep_cmd, timeout=1800)
            if keep_result.returncode == 0 and kept_path.is_file():
                cut_path.unlink(missing_ok=True)
                cut_path = kept_path
            else:
                log.warning(
                    "keep-segments render failed (%s), using full clip: %s",
                    keep_result.returncode,
                    (keep_result.stderr or "")[-400:],
                )
                rendered_duration = duration
                subtitle_transcript = job.get("transcript_json")
                subtitle_start_ms = int(round(clip_start * 1000))
                subtitle_end_ms = int(round(clip_end * 1000))
                kept_path.unlink(missing_ok=True)

        extract_cmd = [
            *_ffmpeg(), "-y", "-i", str(cut_path), "-vn", "-c:a", "libmp3lame", "-q:a", "2", str(audio_path),
        ]
        run(extract_cmd, timeout=120)

        ass_path = generate_ass_from_cut_audio(
            audio_path,
            job_id,
            subtitle_transcript,
            subtitle_start_ms,
            subtitle_end_ms,
            job.get("title") or f"Klip #{job_id}",
            rendered_duration,
            content_type,
            subtitle_language,
        )

        if ass_path and Path(ass_path).is_file():
            ass_file = Path(ass_path)
            final_cmd = [
                *_ffmpeg(), "-y", *_hardware_guards(),
                "-i", str(cut_path),
                "-vf", f"ass={escape_ass_filter_path(ass_file.name)}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(output_path),
            ]
            final_result = run(final_cmd, timeout=1800, cwd=str(ass_file.parent))
        else:
            final_cmd = [*_ffmpeg(), "-y", "-i", str(cut_path), "-c", "copy", "-movflags", "+faststart", str(output_path)]
            final_result = run(final_cmd, timeout=1800)
        for temporary in (raw_path, cut_path, kept_path, audio_path):
            temporary.unlink(missing_ok=True)
        if ass_path:
            Path(ass_path).unlink(missing_ok=True)

        if final_result.returncode != 0 or not output_path.is_file():
            raise RuntimeError((final_result.stderr or "ffmpeg final render failed")[-500:])

        db.update_video_job(job_id, status="completed", clip_path=relative_output)
        caption = build_caption(job, snapped["start_time"], snapped["end_time"], rendered_duration, clip_start)
        file_size = output_path.stat().st_size
        max_bytes = settings.telegram.max_upload_bytes
        # Log every delivery decision. Without it a clip that never left the box
        # (too large, rejected by Telegram, missing chat id) leaves no trace.
        log.info(
            "job %s rendered %.1fMB (limit %.1fMB)",
            job_id, file_size / (1024 * 1024), max_bytes / (1024 * 1024),
        )
        if file_size > max_bytes:
            log.warning(
                "job %s is %.1fMB, above Telegram's %.1fMB limit; compressing first",
                job_id, file_size / (1024 * 1024), max_bytes / (1024 * 1024),
            )
        delivered = file_size <= max_bytes and telegram.send_video(output_path, caption, chat_id)

        drive_url = None
        if not delivered and settings.drive_refresh_token:
            drive_url = upload_clip(output_path, job)
            if drive_url:
                db.update_video_job(job_id, drive_url=drive_url)
                telegram.send_message(
                    f"☁️ KLIP SELESAI (FILE BESAR)\n\nJudul: {job.get('title') or 'Klip'}\n"
                    f"Ukuran: {file_size / (1024 * 1024):.1f} MB\n\n{drive_url}",
                    chat_id=chat_id,
                )
                delivered = True

        if not delivered and file_size > max_bytes:
            compressed = compress_to_fit(output_path, max_bytes, rendered_duration)
            if compressed:
                log.info(
                    "job %s compressed to %.1fMB",
                    job_id, compressed.stat().st_size / (1024 * 1024),
                )
                delivered = telegram.send_video(compressed, caption, chat_id)
                log.info("job %s delivery after compression: %s", job_id, delivered)
                compressed.unlink(missing_ok=True)
            else:
                log.error("job %s compression failed; nothing was sent", job_id)

        if not delivered:
            telegram.send_message(
                f"⚠️ [RENDER SELESAI TAPI BELUM TERKIRIM]\n\nUkuran file: {file_size / (1024 * 1024):.1f} MB\n\n{caption}",
                chat_id=chat_id,
            )
        log.info("job %s delivery: %s", job_id, delivered)

        return {"job_id": job_id, "clip_path": str(output_path), "delivered": delivered, "drive_url": drive_url}
    except Exception as exc:  # noqa: BLE001 - surface every render failure to Telegram
        log.exception("render_clip failed for job %s", job_id)
        for temporary in (raw_path, cut_path, kept_path, audio_path):
            temporary.unlink(missing_ok=True)
        db.update_video_job(job_id, status="failed")
        telegram.send_message(f"🚨 ERROR OMNICLIP 🚨\n\nProses: ProcessVideoClip\nKlip: #{job_id}\nDetail: {exc}",
                              chat_id=chat_id)
        return None
