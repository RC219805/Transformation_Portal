"""Private ledger pressure validates real Materials and Postgres authorities."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from transformation_portal.materials_v4.artifacts import load_evidence
from transformation_portal.orchestrator.storage.operational import PostgresOperationalRecordStore
from transformation_portal.orchestrator.storage.postgres import _SharedEngine
from transformation_portal.photographic_delivery import managed_pressure_ledger as pressure

_SETTINGS = {"history_per_state": 1, "descriptor_regions": 3, "submissions": 5}


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes",
    [
        {"history_per_state": 0},
        {"history_per_state": 26},
        {"descriptor_regions": True},
        {"descriptor_regions": 257},
        {"submissions": 4},
        {"submissions": 9},
        {"unknown": 1},
    ],
)
def test_pressure_ledger_rejects_unbounded_fixture_inputs(changes):
    with pytest.raises(ValueError, match="settings"):
        pressure._settings({**_SETTINGS, **changes})


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "postgresql+asyncpg://local:5432/pressure_test",
        "postgresql+asyncpg://127.0.0.1:5432/pressure",
        "postgresql+asyncpg://127.0.0.1/pressure_test",
        "postgresql+asyncpg://127.0.0.1:5432/pressure_test?host=remote",
        "sqlite:///pressure_test",
    ],
)
def test_pressure_ledger_rejects_nonlocal_or_ambiguous_database_urls(url):
    with pytest.raises(ValueError, match="loopback Postgres"):
        pressure._database_name(url)
    assert pressure._database_name("postgresql+asyncpg://127.0.0.1:5432/pressure_test") == "pressure_test"


@pytest.mark.unit
def test_pressure_ledger_generates_distinct_digest_bound_materials_masks(tmp_path):
    image = pressure._image()
    root = tmp_path / "materials"
    files, fixture = pressure._materials(root, image, 256)
    values = dict(files)
    manifest = json.loads(values["materials.json"])["inputs"][0]
    descriptor = root / manifest["evidence_path"]
    assert manifest["evidence_sha256"] == hashlib.sha256(descriptor.read_bytes()).hexdigest()
    evidence = load_evidence(descriptor, hashlib.sha256(image).hexdigest(), (2, 3))
    assert fixture["mask_files"] == len(evidence.regions) == 256
    assert len({item["mask"]["path"] for item in json.loads(descriptor.read_bytes())["regions"]}) == 256


@pytest.mark.integration
@pytest.mark.asyncio
async def test_managed_pressure_ledger_runs_real_admission_and_cleanup(tmp_path):
    url = os.environ.get("TP_MANAGED_PRESSURE_LEDGER_TEST_DATABASE_URL")
    if not url:
        pytest.skip("fresh dedicated loopback Postgres pressure ledger test database required")
    store = PostgresOperationalRecordStore(database_url=url)
    application = SimpleNamespace(get_operational_record_store=lambda: store)
    task = None
    try:
        ledger = await pressure.prepare_ledger(application, tmp_path.resolve(), "pressure_fixture", _SETTINGS)
        task = asyncio.create_task(ledger.run())
        await asyncio.wait_for(ledger.cleanup_started.wait(), timeout=10)
        assert ledger.admission_started.is_set() and not task.done()
        ledger.admission_release.set()
        report = await asyncio.wait_for(task, timeout=10)
        assert report["cleanup_started_during_admission_hold"] is True
        assert report["cleanup_removed"] == 2
        assert report["cleanup_removed_ready"] == report["cleanup_removed_fenced_deleting"] == 1
        assert report["retained_batches_verified"] == 3
        lock_wait = report["lock_wait_observation"]
        assert lock_wait["observed_waiters"] >= 1
        assert 0 <= lock_wait["seconds_to_first_observation"] <= lock_wait["observation_timeout_seconds"]
        assert report["accepted"] == 4
        assert report["new_attempts"] == 6
        assert report["replayed"] == 8
        assert report["backpressure"] == {"global": 1, "tenant": 1}
        assert report["counts_delta"]["references"] == 4
        assert report["counts_delta"]["dispatch_outbox"] == 4
        assert report["counts_after"]["active"] == 0
        assert report["timings"]["upload_reference_sql_including_lock_wait"]["count"] == 4
        assert min(report["frozen_path_counts"]) > _SETTINGS["descriptor_regions"]
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await _SharedEngine.dispose(url)
