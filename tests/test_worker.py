from __future__ import annotations

import asyncio

from omniclip import queue, trends, worker


def test_job_hunt_enqueues_inside_running_event_loop(monkeypatch) -> None:
    enqueued: list[tuple[str, dict]] = []

    def fake_hunt(keyword, mode, limit, options, dispatch=None):
        if dispatch is not None:
            dispatch("https://youtu.be/abc123", options.get("chat_id"), mode)
        return [{"url": "https://youtu.be/abc123", "title": "Podcast"}]

    async def fake_enqueue(name: str, **kwargs):
        enqueued.append((name, kwargs))
        return "job-1"

    monkeypatch.setattr(trends, "hunt", fake_hunt)
    monkeypatch.setattr(queue, "enqueue", fake_enqueue)

    picked = asyncio.run(worker.job_hunt({}, "podcast indonesia", "podcast", 1))
    assert len(picked) == 1
    assert enqueued == [
        (
            "job_analyze",
            {
                "video_url": "https://youtu.be/abc123",
                "chat_id": None,
                "content_type": "podcast",
            },
        )
    ]
