"""Observe full photographic renders and bounded Review queue pressure in a private worker."""

from __future__ import annotations

import asyncio
import hashlib
import io
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlencode


def _render_target(base: str, item: dict[str, Any], max_edge: int) -> str:
    return (
        base
        + "/render?"
        + urlencode(
            {
                "artifact_path": item["path"],
                "sha256": item["sha256"],
                "source_identity_sha256": item["sha256"],
                "max_edge": max_edge,
                "view": "clip_srgb",
            }
        )
    )


def _render_evidence(response: Any, source_sha256: str, max_edge: int) -> dict[str, Any]:
    from PIL import Image

    expected = {
        "content-type": "image/png",
        "cache-control": "no-store",
        "x-content-type-options": "nosniff",
        "x-tp-source-sha256": source_sha256,
        "x-tp-source-identity-sha256": source_sha256,
        "x-tp-presentation-view": "clip_srgb",
        "x-tp-display-transform": "linear_srgb_to_8bit_srgb_clip_v1",
    }
    if response.status_code != 200 or any(response.headers.get(key) != value for key, value in expected.items()):
        raise ValueError("Pressure render returned a different source or display contract")
    body = response.content
    if not 0 < len(body) <= 4 * max_edge**2 + 1024**2:
        raise ValueError("Pressure render exceeded the bounded PNG size")
    with Image.open(io.BytesIO(body)) as image:
        width, height = image.size
        if image.format != "PNG" or not 0 < min(width, height) <= max(width, height) <= max_edge:
            raise ValueError("Pressure render exceeded its full PNG geometry")
        image.verify()
    if response.headers.get("x-tp-native-width") != str(width) or response.headers.get("x-tp-native-height") != str(height):
        raise ValueError("Pressure render geometry headers differ from its PNG")
    return {
        "max_edge": max_edge,
        "width": width,
        "height": height,
        "source_sha256": source_sha256,
        "size_bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }


@contextmanager
def _hold_full_render(held_edge: int) -> Iterator[tuple[threading.Event, threading.Event]]:
    from transformation_portal.orchestrator import photographic_review_service as service
    from transformation_portal.orchestrator.photographic_admission import current_review_lease

    entered, release = threading.Event(), threading.Event()
    original = service._display_with_geometry

    def display(image: Any, crop: Any = None, max_edge: int = 1600, view: str = "clip_srgb") -> Any:
        if crop is None and max_edge == held_edge:
            lease = current_review_lease.get()
            if lease is None or not lease.cost.interactive or entered.is_set():
                raise RuntimeError("Pressure render did not own one interactive render lease")
            entered.set()
            if not release.wait(15):
                raise TimeoutError("Pressure workload did not release its full render barrier")
        return original(image, crop, max_edge, view)

    service._display_with_geometry = display
    try:
        yield entered, release
    finally:
        release.set()
        service._display_with_geometry = original


async def _probe_tenant_queue(
    request: Callable[..., Awaitable[Any]], base: str, item: dict[str, Any], admission: Any
) -> dict[str, Any]:
    baseline = admission.snapshot()
    queue_limit = admission.config.tenant_queued
    if baseline["queued"] != 1 or baseline["active"] != admission.config.tenant_slots:
        raise RuntimeError("Pressure queue probe requires the native, render, and queued thumbnail owners")
    # The request-ticket limit can reject first when the occupied slots and
    # full queue already account for every permitted tenant request.
    reason = (
        "tenant_outstanding_limit"
        if baseline["active"] + queue_limit >= admission.config.tenant_outstanding
        else "tenant_queue_limit"
    )

    # Each key is distinct, so coalescing cannot hide a waiter. Stop before the
    # interactive admission deadline and drain waiters while both slots are held.
    tasks = [
        asyncio.create_task(request("GET", _render_target(base, item, 1400 + index), expected_status=None))
        for index in range(queue_limit)
    ]
    started = time.monotonic()
    try:
        async with asyncio.timeout(admission.config.interactive_wait_seconds - 1):
            completed, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            while admission.snapshot()["queued"] < queue_limit and sum(task.done() for task in tasks) == 1:
                await asyncio.sleep(0.005)
            if len(completed) != 1 or admission.snapshot()["queued"] != queue_limit:
                raise RuntimeError("Pressure queue probe did not reach the governed tenant queue limit")
        response = next(iter(completed)).result()
        error = response.json().get("error", {})
        if (
            response.status_code != 429
            or error.get("code") != "RESOURCE_EXHAUSTED"
            or error.get("details", {}).get("reason") != reason
            or response.headers.get("retry-after") != "1"
        ):
            raise RuntimeError("Pressure queue probe did not receive typed tenant backpressure")
        evidence = {"status": 429, "reason": reason, "queued": queue_limit, "requests": len(tasks)}
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if admission.snapshot()["queued"] != baseline["queued"]:
        raise RuntimeError("Pressure queue waiters did not drain to the existing thumbnail")
    return {**evidence, "scope": "signed_review_http_single_tenant", "elapsed_seconds_with_drain": time.monotonic() - started}


async def _probe_process_queue(admission: Any) -> dict[str, Any]:
    from transformation_portal.orchestrator.photographic_admission import ReviewOverload, operation_cost

    baseline = admission.snapshot()
    config = admission.config
    remaining = config.queued - baseline["queued"]
    if baseline["queued"] != 1 or baseline["active"] != config.tenant_slots or remaining < 1:
        raise RuntimeError("Pressure process probe requires the native, render, and queued thumbnail owners")
    cost = operation_cost("thumbnail", config)

    async def enter(tenant: str) -> None:
        async with admission.request(tenant):
            lease = await admission.acquire(tenant, cost)
            await lease.release()
            raise RuntimeError("Pressure process queue unexpectedly admitted a synthetic waiter")

    tenants = [f"qualification_pressure_{index // config.tenant_queued}" for index in range(remaining)]
    tasks = [asyncio.create_task(enter(tenant)) for tenant in tenants]
    started = time.monotonic()
    try:
        async with asyncio.timeout(2):
            while admission.snapshot()["queued"] < config.queued:
                for task in tasks:
                    if task.done():
                        task.result()
                await asyncio.sleep(0.005)
            try:
                await enter("qualification_pressure_rejection_probe")
            except ReviewOverload as error:
                if error.status != 503 or error.reason != "process_queue_limit" or not error.retriable:
                    raise RuntimeError("Pressure process probe did not receive typed queue backpressure") from error
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    final = admission.snapshot()
    if any(final[key] != baseline[key] for key in ("active", "queued", "outstanding")):
        raise RuntimeError("Pressure process queue waiters did not drain to the held operations")
    return {
        "scope": "direct_process_scheduler_synthetic_tenants",
        "status": 503,
        "reason": "process_queue_limit",
        "queued": config.queued,
        "synthetic_tenants_queued": len(set(tenants)),
        "requests": len(tasks) + 1,
        "elapsed_seconds_with_drain": time.monotonic() - started,
    }


async def measure_full_render(
    request: Callable[..., Awaitable[Any]],
    base: str,
    item: dict[str, Any],
    admission: Any,
    *,
    max_edge: int,
    require_overlap: Callable[[], None],
    probe_queues: bool = False,
) -> dict[str, Any]:
    from transformation_portal.photographic_delivery.managed_qualification import _wait_for_barrier

    started = time.monotonic()
    with _hold_full_render(max_edge) as (entered, release):
        task = asyncio.create_task(request("GET", _render_target(base, item, max_edge)))
        try:
            await _wait_for_barrier(task, entered, "full render", timeout=8)
            require_overlap()
            overlap = admission.snapshot()
            queue_evidence = {}
            if probe_queues:
                queue_evidence["tenant_queue"] = await _probe_tenant_queue(request, base, item, admission)
                queue_evidence["process_queue"] = await _probe_process_queue(admission)
            require_overlap()
            release.set()
            response = await asyncio.wait_for(task, 12)
            require_overlap()
            evidence = _render_evidence(response, item["sha256"], max_edge)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return {
        **evidence,
        "elapsed_seconds": time.monotonic() - started,
        "admission_at_render_barrier": overlap,
        **queue_evidence,
    }
