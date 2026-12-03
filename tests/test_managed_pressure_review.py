"""Contract checks for the private Review pressure observer."""

import asyncio
import io
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from PIL import Image

from transformation_portal.photographic_delivery import managed_pressure_review as pressure

pytestmark = pytest.mark.unit

SOURCE = "a" * 64
ITEM = {"path": "v6/source.tif", "sha256": SOURCE}


def _response(*, digest: str = SOURCE, width: int = 2, headers: dict[str, str] | None = None) -> httpx.Response:
    buffer = io.BytesIO()
    Image.new("RGB", (width, 1)).save(buffer, format="PNG")
    return httpx.Response(
        200,
        content=buffer.getvalue(),
        headers={
            "content-type": "image/png",
            "cache-control": "no-store",
            "x-content-type-options": "nosniff",
            "x-tp-source-sha256": SOURCE,
            "x-tp-source-identity-sha256": digest,
            "x-tp-presentation-view": "clip_srgb",
            "x-tp-display-transform": "linear_srgb_to_8bit_srgb_clip_v1",
            "x-tp-native-width": str(width),
            "x-tp-native-height": "1",
            **(headers or {}),
        },
    )


@pytest.mark.parametrize(
    "response,match",
    [
        (_response(digest="b" * 64), "different source"),
        (_response(width=3), "full PNG geometry"),
        (_response(headers={"x-tp-native-height": "2"}), "geometry headers"),
    ],
)
def test_render_evidence_rejects_invalid_identity_or_bounds(response, match):
    with pytest.raises(ValueError, match=match):
        pressure._render_evidence(response, SOURCE, 2)


@pytest.mark.asyncio
async def test_full_render_observes_real_renderer_entry_and_rechecks_overlap(monkeypatch):
    from transformation_portal.orchestrator import photographic_review_service as service
    from transformation_portal.orchestrator.photographic_admission import current_review_lease

    phases = []

    def display(_image, crop, max_edge, view):
        assert (crop, max_edge, view) == (None, 1599, "clip_srgb")
        phases.append("renderer completed")

    monkeypatch.setattr(service, "_display_with_geometry", display)

    async def request(method, target):
        assert method == "GET"
        url = urlsplit(target)
        assert url.path == "/review/render"
        assert parse_qs(url.query) == {
            "artifact_path": [ITEM["path"]],
            "sha256": [SOURCE],
            "source_identity_sha256": [SOURCE],
            "max_edge": ["1599"],
            "view": ["clip_srgb"],
        }
        token = current_review_lease.set(SimpleNamespace(cost=SimpleNamespace(interactive=True)))
        try:
            await asyncio.to_thread(service._display_with_geometry, None, None, 1599, "clip_srgb")
        finally:
            current_review_lease.reset(token)
        return _response()

    result = await pressure.measure_full_render(
        request,
        "/review",
        ITEM,
        SimpleNamespace(snapshot=lambda: {"active": 2}),
        max_edge=1599,
        require_overlap=lambda: phases.append("overlap checked"),
    )
    assert phases == ["overlap checked", "overlap checked", "renderer completed", "overlap checked"]
    assert result["source_sha256"] == SOURCE
    assert result["width"] == 2
    assert result["admission_at_render_barrier"] == {"active": 2}
    assert service._display_with_geometry is display


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,outstanding_limit,valid",
    [("tenant_queue_limit", 8, True), ("tenant_outstanding_limit", 5, True), ("process_queue_limit", 5, False)],
)
async def test_same_tenant_queue_is_typed_and_drained(reason, outstanding_limit, valid):
    queued = 1
    started = []

    async def request(method, target, *, expected_status):
        nonlocal queued
        assert method == "GET" and expected_status is None
        started.append(target)
        if queued == 3:
            return httpx.Response(
                429,
                headers={"retry-after": "1"},
                json={"error": {"code": "RESOURCE_EXHAUSTED", "details": {"reason": reason}}},
            )
        queued += 1
        try:
            await asyncio.Future()
        finally:
            queued -= 1

    admission = SimpleNamespace(
        snapshot=lambda: {"active": 2, "queued": queued},
        config=SimpleNamespace(
            tenant_slots=2, tenant_queued=3, tenant_outstanding=outstanding_limit, interactive_wait_seconds=5
        ),
    )
    if valid:
        result = await pressure._probe_tenant_queue(request, "/review", ITEM, admission)
        assert result["status"] == 429 and result["reason"] == reason and result["queued"] == 3
    else:
        with pytest.raises(RuntimeError, match="typed tenant backpressure"):
            await pressure._probe_tenant_queue(request, "/review", ITEM, admission)
    assert queued == 1
    assert len(set(started)) == 3


@pytest.mark.asyncio
async def test_actual_scheduler_reaches_tenant_and_process_limits_then_drains():
    from transformation_portal.orchestrator.photographic_admission import (
        PhotographicAdmissionController,
        ReviewAdmissionConfig,
        ReviewOverload,
        operation_cost,
    )

    config = ReviewAdmissionConfig(enabled=True)
    admission = PhotographicAdmissionController(config)
    tenant = "held_review_tenant"
    bulk = operation_cost("thumbnail", config)
    interactive = operation_cost("render", config)

    async def occupy_queue(cost):
        async with admission.request(tenant):
            lease = await admission.acquire(tenant, cost)
            await lease.release()
            pytest.fail("A waiting request acquired the occupied Review slot")

    async def request(method, target, *, expected_status):
        assert method == "GET" and urlsplit(target).path == "/review/render" and expected_status is None
        try:
            await occupy_queue(interactive)
        except ReviewOverload as error:
            return httpx.Response(
                error.status,
                headers={"retry-after": "1"},
                json={"error": {"code": "RESOURCE_EXHAUSTED", "details": {"reason": error.reason}}},
            )

    async with admission.request(tenant), admission.request(tenant):
        native = await admission.acquire(tenant, bulk)
        render = await admission.acquire(tenant, interactive)
        thumbnail = asyncio.create_task(occupy_queue(bulk))
        try:
            async with asyncio.timeout(1):
                while admission.snapshot()["queued"] < 1:
                    await asyncio.sleep(0.005)
            same_tenant = await pressure._probe_tenant_queue(request, "/review", ITEM, admission)
            assert same_tenant["status"] == 429
            assert same_tenant["reason"] == "tenant_outstanding_limit"
            assert same_tenant["queued"] == 6

            process = await pressure._probe_process_queue(admission)
            assert process["status"] == 503
            assert process["reason"] == "process_queue_limit"
            assert process["queued"] == 24
            assert process["synthetic_tenants_queued"] == 4
            assert process["scope"] == "direct_process_scheduler_synthetic_tenants"
            snapshot = admission.snapshot()
            assert (snapshot["active"], snapshot["queued"], snapshot["outstanding"]) == (2, 1, 3)
        finally:
            thumbnail.cancel()
            await asyncio.gather(thumbnail, return_exceptions=True)
            await render.release()
            await native.release()
    await admission.close()
    snapshot = admission.snapshot()
    assert all(
        snapshot[key] == 0 for key in ("active", "queued", "outstanding", "memory_reserved_bytes", "scratch_reserved_bytes")
    )
