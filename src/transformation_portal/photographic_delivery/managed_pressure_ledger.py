"""Private synthetic Postgres ledger pressure for the supervised managed campaign."""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import math
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from sqlalchemy import event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from transformation_portal.ingest.canonical_json import canonicalize_json
from transformation_portal.ingest.upload_recovery import (
    UploadBatchLock,
    cleanup_correlated_batches,
    initialize_batch,
    seal_completion,
    verify_completion,
)
from transformation_portal.ingest.upload_staging import IncomingUpload, build_batch_id, stage_upload_batch
from transformation_portal.orchestrator import upload_receipts
from transformation_portal.orchestrator.artifact_store.generation import GenerationPublisher
from transformation_portal.orchestrator.dispatch import DispatchLocator
from transformation_portal.orchestrator.models import (
    AdmissionCapacityModel,
    DispatchAttemptModel,
    JobModel,
    OperationalOutboxModel,
    UploadJobReferenceModel,
    UploadReceiptModel,
)
from transformation_portal.orchestrator.photographic_admission import drain_owned
from transformation_portal.orchestrator.photography_adapter import PhotographyBindings
from transformation_portal.orchestrator.storage.base import JobRecord
from transformation_portal.orchestrator.storage.operational import AdmissionRejected, PostgresOperationalRecordStore
from transformation_portal.orchestrator.storage.postgres import _SharedEngine
from transformation_portal.orchestrator.submissions import SubmissionIdentity, submission_intent
from transformation_portal.orchestrator.upload_receipts import PostgresUploadReceiptStore, UploadReservation

_LIMITS = {"history_per_state": (1, 25), "descriptor_regions": (1, 256), "submissions": (5, 8)}
_GLOBAL_LIMIT = 4
_TENANT_LIMIT = 2
_OWNER = hashlib.sha256(b"private managed pressure fixture").hexdigest()
_ACTIVITY_TIMEOUT = 90
_LOCK_OBSERVATION_SECONDS = 4
_LOCK_POLL_SECONDS = 0.05


def _settings(values: dict[str, int]) -> dict[str, int]:
    if set(values) != _LIMITS.keys() or any(
        type(values[name]) is not int or not low <= values[name] <= high for name, (low, high) in _LIMITS.items()
    ):
        raise ValueError("Invalid managed pressure ledger settings")
    return dict(values)


def _database_name(database_url: str) -> str:
    try:
        url = make_url(database_url)
        if (
            url.get_backend_name() != "postgresql"
            or not ipaddress.ip_address(url.host or "").is_loopback
            or not url.port
            or not 1 <= url.port <= 65535
            or not (url.database or "").endswith("_test")
            or url.query
        ):
            raise ValueError
    except (ArgumentError, ValueError):
        raise ValueError("Managed pressure ledger requires an explicit loopback Postgres *_test database") from None
    return str(url.database)


def _statistics(samples: list[float]) -> dict[str, int | float | None]:
    ordered = sorted(samples)
    count = len(ordered)
    return {
        "count": count,
        "p50_seconds": ordered[math.ceil(count * 0.5) - 1] if count else None,
        "p95_seconds": ordered[math.ceil(count * 0.95) - 1] if count else None,
        "max_seconds": ordered[-1] if count else None,
    }


async def _stage(
    store: PostgresUploadReceiptStore,
    root: Path,
    tenant: str,
    files: list[tuple[str, bytes]],
    now: float,
    expires: float,
) -> tuple[UploadReservation, Path]:
    batch_id = build_batch_id(now)
    item = UploadReservation(
        batch_id, tenant, _OWNER, str(uuid.uuid4()), uuid.uuid4().hex, str(root / batch_id), "staging", now, expires
    )
    lock = UploadBatchLock(root, batch_id)
    try:
        if not lock.acquire():
            raise RuntimeError("Private fixture upload lock is already owned")
        await store.reserve(item)
        initialize_batch(item)
        result = stage_upload_batch(
            upload_root=root,
            uploads=[IncomingUpload(name, io.BytesIO(data)) for name, data in files],
            now=now,
            reserved_batch_id=batch_id,
            cleanup_on_error=False,
        )
        digest = seal_completion(item, result)
        response_data = result.to_response_data()
        await store.complete(item, digest, response_data)
        return replace(item, state="ready", receipt_sha256=digest, response_data=response_data), Path(result.input_dir)
    finally:
        lock.close()


def _image() -> bytes:
    from PIL import Image

    output = io.BytesIO()
    Image.new("RGB", (3, 2), color=(32, 64, 96)).save(output, format="PNG")
    return output.getvalue()


def _materials(root: Path, image: bytes, regions: int) -> tuple[list[tuple[str, bytes]], dict[str, int]]:
    import numpy as np

    from transformation_portal.lux_depth_v4.materials import MATERIALS_MANIFEST_SCHEMA
    from transformation_portal.materials_v4.artifacts import load_evidence, write_evidence
    from transformation_portal.materials_v4.contracts import MaterialEvidence, RegionEvidence

    root.mkdir(mode=0o700)
    source_digest = hashlib.sha256(image).hexdigest()
    shape = (2, 3)
    evidence = MaterialEvidence(
        source_digest,
        shape,
        tuple(
            RegionEvidence(f"water-{index:04d}", "water", np.full(shape, (index + 1) / regions, dtype=np.float32), 0.9)
            for index in range(regions)
        ),
    )
    descriptor = root / "evidence.json"
    write_evidence(evidence, descriptor)
    if load_evidence(descriptor, source_digest, shape).content_hash() != evidence.content_hash():
        raise RuntimeError("Synthetic Materials descriptor cannot reproduce its semantic identity")
    descriptor_bytes = descriptor.read_bytes()
    manifest = canonicalize_json(
        {
            "schema": MATERIALS_MANIFEST_SCHEMA,
            "inputs": [
                {
                    "path": "image.png",
                    "source_sha256": source_digest,
                    "evidence_path": descriptor.name,
                    "evidence_sha256": hashlib.sha256(descriptor_bytes).hexdigest(),
                    "shape": list(shape),
                }
            ],
        }
    )
    files = [(path.relative_to(root).as_posix(), path.read_bytes()) for path in sorted(root.rglob("*")) if path.is_file()]
    if len(files) != regions + 1:
        raise RuntimeError("Synthetic Materials descriptor did not emit one distinct mask path per region")
    return [*files, ("materials.json", manifest)], {
        "sources": 1,
        "descriptors": 1,
        "descriptor_regions": regions,
        "descriptor_bytes": len(descriptor_bytes),
        "mask_files": regions,
        "fixture_bytes": len(image) + len(manifest) + sum(len(data) for _, data in files),
    }


@dataclass(frozen=True)
class _Plan:
    source: Path
    manifest: Path | None
    output: Path
    plan: bytes
    bindings: bytes


def _plan(source: Path, output: Path, manifest: Path | None = None) -> _Plan:
    from transformation_portal.lux_depth_v5.lifecycle import LuxDepthV5Request, prepare

    prepared = prepare(
        LuxDepthV5Request(source, output, input_color="srgb", materials_manifest=manifest),
        publisher=GenerationPublisher(artifact_store=None, record_store=None),
    )
    bindings = PhotographyBindings.from_payload(
        {
            "schema": "tp.job.photography.bindings.v1",
            "input_root": str(source),
            "runtime_python": str(Path(sys.executable).resolve()),
            "raw_python": None,
            "cache_root": None,
            "companion_root": None,
            "materials_root": str(manifest.parent) if manifest is not None else None,
        }
    )
    return _Plan(source, manifest, output, prepared.canonical_plan_bytes, bindings.canonical_bytes)


@dataclass(frozen=True)
class _Attempt:
    tenant: str
    record: JobRecord
    identity: SubmissionIdentity
    plan: _Plan

    @classmethod
    def create(cls, tenant: str, plan: _Plan) -> _Attempt:
        args = {"input_dir": str(plan.source), "output_dir": str(plan.output)}
        if plan.manifest is not None:
            args["materials_manifest"] = str(plan.manifest)
        request = {"pipeline": "lux-depth-v5", "args": args}
        record = JobRecord(
            id="pressure_" + uuid.uuid4().hex,
            created_at=time.time(),
            request=request,
            effective_request={**request, "tenant_id": tenant},
        )
        return cls(tenant, record, SubmissionIdentity(uuid.uuid4().hex, _OWNER, submission_intent(request)), plan)

    async def admit(self, store: PostgresOperationalRecordStore, *, replay: bool = False) -> DispatchLocator:
        record = replace(self.record, id="pressure_replay_" + uuid.uuid4().hex) if replay else self.record
        return await store.admit(
            record,
            self.plan.plan,
            tenant_id=self.tenant,
            output_root=str(self.plan.output / record.id),
            requested_output_root=str(self.plan.output),
            global_limit=_GLOBAL_LIMIT,
            tenant_limit=_TENANT_LIMIT,
            execution_bindings=self.plan.bindings,
            submission=self.identity,
        )


@dataclass
class ManagedPressureLedger:
    records: PostgresOperationalRecordStore
    receipts: PostgresUploadReceiptStore
    upload_root: Path
    now: float
    fixture: dict[str, int]
    primary: list[_Attempt]
    secondary: list[_Attempt]
    global_probe: _Attempt | None
    deleting: list[UploadReservation]
    due: UploadReservation
    pinned: list[UploadReservation]
    targets: tuple[UploadReservation, UploadReservation]
    admission_started: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    admission_release: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    cleanup_started: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    async def _counts(self) -> dict[str, int]:
        async with self.receipts._session() as session:
            models = {
                "jobs": JobModel,
                "attempts": DispatchAttemptModel,
                "references": UploadJobReferenceModel,
            }
            counts = {
                label: int(await session.scalar(select(func.count()).select_from(model)) or 0)
                for label, model in models.items()
            }
            for kind in ("dispatch", "event"):
                counts[f"{kind}_outbox"] = int(
                    await session.scalar(
                        select(func.count()).select_from(OperationalOutboxModel).where(OperationalOutboxModel.kind == kind)
                    )
                    or 0
                )
            counts["consumed_keys"] = int(
                await session.scalar(
                    select(func.count())
                    .select_from(DispatchAttemptModel)
                    .where(DispatchAttemptModel.submission_key.is_not(None))
                )
                or 0
            )
            counts["active"] = int(await session.scalar(select(func.sum(AdmissionCapacityModel.active))) or 0)
            return counts

    async def run(self) -> dict[str, Any]:
        """Measure direct store admissions and an actual ownership-aware cleanup pass."""
        before = await self._counts()
        if before["active"]:
            raise RuntimeError("Managed pressure ledger started with active dispatch capacity")
        timings: dict[str, list[float]] = defaultdict(list)
        frozen_path_counts: list[int] = []
        actual_scopes: Counter[str] = Counter()
        active = [*self.primary, *self.secondary, *([self.global_probe] if self.global_probe else [])]
        primary_ids = {attempt.record.id for attempt in self.primary}
        original_paths = upload_receipts._admitted_source_paths
        original_bind = upload_receipts.bind_upload_references
        engine, _ = await _SharedEngine.get(self.records.database_url)
        sql_in_progress: dict[int, tuple[str, float]] = {}
        holder_pid = None
        observation_finished = asyncio.Event()

        def observe_paths(plan_bytes, bindings, **kwargs):
            started = time.monotonic()
            paths = original_paths(plan_bytes, bindings, **kwargs)
            timings["frozen_read_resolution"].append(time.monotonic() - started)
            return paths

        async def observe_bind(session, record, tenant_id, **kwargs):
            nonlocal holder_pid
            started = time.monotonic()
            await original_bind(session, record, tenant_id, **kwargs)
            timings["upload_reference_binding"].append(time.monotonic() - started)
            if record.id in primary_ids:
                frozen_path_counts.append(len(kwargs["frozen_read_paths"]))
                if not self.admission_started.is_set():
                    holder_pid = await session.scalar(text("SELECT pg_backend_pid()"))
                    self.admission_started.set()
                    await asyncio.wait_for(self.admission_release.wait(), _ACTIVITY_TIMEOUT)
                    await observation_finished.wait()

        def before_sql(_conn, _cursor, statement, _parameters, context, _executemany):
            if "unnest(" in statement and "FROM upload_receipts" in statement and "FOR UPDATE" in statement:
                sql_in_progress[id(context)] = ("upload_reference_sql_including_lock_wait", time.monotonic())
            elif "FROM admission_capacity" in statement and "FOR UPDATE" in statement:
                sql_in_progress[id(context)] = ("capacity_sql_including_lock_wait", time.monotonic())
            elif "pg_advisory_xact_lock" in statement:
                sql_in_progress[id(context)] = ("submission_key_sql_including_lock_wait", time.monotonic())

        def after_sql(_conn, _cursor, _statement, _parameters, context, _executemany):
            measured = sql_in_progress.pop(id(context), None)
            if measured:
                label, started = measured
                timings[label].append(time.monotonic() - started)

        async def admit(attempt: _Attempt) -> DispatchLocator | AdmissionRejected:
            started = time.monotonic()
            try:
                return await attempt.admit(self.records)
            except AdmissionRejected as error:
                label = "global" if error.scope == "global" else "tenant"
                actual_scopes[label] += 1
                return error
            finally:
                timings["new_admission"].append(time.monotonic() - started)

        async def group(attempts: list[_Attempt]) -> list[tuple[_Attempt, DispatchLocator]]:
            gate = asyncio.Event()

            async def launch(attempt: _Attempt):
                await gate.wait()
                return await admit(attempt)

            async with asyncio.TaskGroup() as pending:
                tasks = [pending.create_task(launch(attempt)) for attempt in attempts]
                gate.set()
            return [
                (attempt, result)
                for attempt, task in zip(attempts, tasks)
                if isinstance(result := task.result(), DispatchLocator)
            ]

        async def sweep():
            await self.admission_started.wait()
            if self.admission_release.is_set():
                raise RuntimeError("Managed pressure cleanup did not start during the held admission transaction")
            self.cleanup_started.set()
            started = time.monotonic()
            try:
                removed = await cleanup_correlated_batches(self.receipts, self.upload_root, self.now + 9_000, set())
                if set(removed) != {item.batch_id for item in [*self.deleting, self.due]}:
                    raise RuntimeError("Managed pressure cleanup changed unexpected upload ownership")
                return len(removed)
            finally:
                timings["receipt_cleanup"].append(time.monotonic() - started)

        async def observe_lock_wait():
            await self.admission_started.wait()
            started = time.monotonic()
            samples = 0
            try:
                async with asyncio.timeout(_LOCK_OBSERVATION_SECONDS), engine.connect() as connection:
                    while True:
                        waiting = await connection.scalar(
                            text(
                                "SELECT count(*) FROM pg_stat_activity "
                                "WHERE datname = current_database() AND wait_event_type = 'Lock' "
                                "AND :holder = ANY(pg_blocking_pids(pid))"
                            ),
                            {"holder": holder_pid},
                        )
                        await connection.commit()
                        samples += 1
                        if waiting:
                            return {
                                "scope": "postgres_lock_waiters_blocked_by_held_primary_admission",
                                "samples": samples,
                                "observed_waiters": int(waiting),
                                "seconds_to_first_observation": time.monotonic() - started,
                                "observation_timeout_seconds": _LOCK_OBSERVATION_SECONDS,
                            }
                        await asyncio.sleep(_LOCK_POLL_SECONDS)
            except TimeoutError:
                raise RuntimeError(
                    "Managed pressure could not observe a Postgres waiter blocked by primary admission"
                ) from None
            finally:
                observation_finished.set()

        accepted = []
        participants = []
        event.listen(engine.sync_engine, "before_cursor_execute", before_sql)
        event.listen(engine.sync_engine, "after_cursor_execute", after_sql)
        upload_receipts._admitted_source_paths = observe_paths
        upload_receipts.bind_upload_references = observe_bind
        try:
            async with asyncio.timeout(_ACTIVITY_TIMEOUT):
                sweep_task = asyncio.create_task(sweep())
                observation = asyncio.create_task(observe_lock_wait())
                participants.extend((sweep_task, observation))
                accepted.extend(await group(self.primary))
                lock_wait = await observation
                if len(accepted) != _TENANT_LIMIT or actual_scopes["tenant"] != len(self.primary) - _TENANT_LIMIT:
                    raise RuntimeError("Managed pressure tenant backpressure differs from its configured capacity")
                accepted.extend(await group(self.secondary))
                if self.global_probe is not None and not isinstance(await admit(self.global_probe), AdmissionRejected):
                    raise RuntimeError("Managed pressure global backpressure admitted an extra job")
                if len(accepted) != _GLOBAL_LIMIT or not actual_scopes["global"]:
                    raise RuntimeError("Managed pressure did not reach the configured global capacity")
                cleaned = await sweep_task

                read_count = len(timings["frozen_read_resolution"])
                binding_count = len(timings["upload_reference_binding"])
                if (
                    read_count != len(active)
                    or binding_count != len(accepted)
                    or len(frozen_path_counts) != _TENANT_LIMIT
                    or min(frozen_path_counts) <= self.fixture["mask_files"]
                ):
                    raise RuntimeError("Managed pressure did not observe the expected frozen read and bind work")
                for attempt, expected in accepted:
                    started = time.monotonic()
                    actual, same = await asyncio.gather(
                        attempt.admit(self.records, replay=True), attempt.admit(self.records, replay=True)
                    )
                    timings["same_key_replay_pair"].append(time.monotonic() - started)
                    receipt = await self.records.submission_receipt(attempt.tenant, _OWNER, attempt.identity.key)
                    if actual != expected or same != expected or receipt is None or receipt.job_id != expected.job_id:
                        raise RuntimeError("Managed pressure replay differs from its consumed identity")
                if (
                    len(timings["frozen_read_resolution"]) != read_count
                    or len(timings["upload_reference_binding"]) != binding_count
                ):
                    raise RuntimeError("Managed pressure replay repeated frozen reads or upload binding")
                await self._verify_references(accepted, primary_ids)
                retained_batches = await self._verify_retained_seals()
        finally:
            self.admission_release.set()
            for participant in participants:
                participant.cancel()
            await asyncio.gather(*participants, return_exceptions=True)
            upload_receipts._admitted_source_paths = original_paths
            upload_receipts.bind_upload_references = original_bind
            event.remove(engine.sync_engine, "before_cursor_execute", before_sql)
            event.remove(engine.sync_engine, "after_cursor_execute", after_sql)
            started = time.monotonic()
            await drain_owned(asyncio.wait_for(self._drain(active), _ACTIVITY_TIMEOUT))
            timings["admission_drain"].append(time.monotonic() - started)

        after = await self._counts()
        delta = {key: after[key] - before[key] for key in before}
        if delta != {
            "jobs": 4,
            "attempts": 4,
            "dispatch_outbox": 4,
            "event_outbox": 4,
            "references": 4,
            "consumed_keys": 4,
            "active": 0,
        }:
            raise RuntimeError("Managed pressure ledger retained unexpected admissions, references or capacity")
        return {
            "schema": "tp.photo.private_managed_pressure_ledger.v1",
            "scope": "postgres_store_admission_reference_binding_and_real_upload_cleanup",
            "descriptor_scope": "one_valid_descriptor_at_configured_region_count",
            "fixtures": self.fixture,
            "frozen_path_counts": sorted(frozen_path_counts),
            "new_attempts": len(active),
            "accepted": len(accepted),
            "replayed": len(accepted) * 2,
            "backpressure": dict(sorted(actual_scopes.items())),
            "cleanup_removed": cleaned,
            "cleanup_removed_ready": 1,
            "cleanup_removed_fenced_deleting": len(self.deleting),
            "cleanup_started_during_admission_hold": True,
            "retained_batches_verified": retained_batches,
            "lock_wait_observation": lock_wait,
            "counts_before": before,
            "counts_after": after,
            "counts_delta": delta,
            "timings": {label: _statistics(samples) for label, samples in sorted(timings.items())},
        }

    async def _verify_references(self, accepted: list[tuple[_Attempt, DispatchLocator]], primary_ids: set[str]) -> None:
        async with self.receipts._session() as session:
            for attempt, locator in accepted:
                batch_ids = await session.scalars(
                    select(UploadJobReferenceModel.batch_id).where(UploadJobReferenceModel.job_id == locator.job_id)
                )
                expected = {item.batch_id for item in self.targets} if attempt.record.id in primary_ids else set()
                if set(batch_ids) != expected:
                    raise RuntimeError("Managed pressure admission pinned unexpected frozen input batches")
            states = await session.execute(
                select(UploadReceiptModel.state, func.count())
                .where(
                    UploadReceiptModel.batch_id.in_(
                        [item.batch_id for item in [*self.deleting, self.due, *self.pinned, *self.targets]]
                    )
                )
                .group_by(UploadReceiptModel.state)
            )
            if dict(states.all()) != {"expired": len(self.deleting) + 1, "ready": len(self.pinned) + len(self.targets)}:
                raise RuntimeError("Managed pressure cleanup produced unexpected durable receipt states")

    async def _verify_retained_seals(self) -> int:
        retained = [*self.pinned, *self.targets]
        for item in retained:
            current = await self.receipts.get(item.tenant_id, item.owner_sha256, item.request_id)
            if current is None or current.state != "ready" or current.generation != item.generation:
                raise RuntimeError("Managed pressure cleanup lost retained upload ownership")
            seal, data = await asyncio.to_thread(verify_completion, current, max_files=self.fixture["mask_files"] + 2)
            if seal != item.receipt_sha256 or data != item.response_data or data != current.response_data:
                raise RuntimeError("Managed pressure cleanup changed retained upload seal or bytes")
        return len(retained)

    async def _drain(self, attempts: list[_Attempt]) -> None:
        for attempt in attempts:
            if await self.records.get_locator(attempt.record.id) is not None:
                await self.records.cancel_dispatch(attempt.record.id, attempt.tenant)


async def prepare_ledger(application: Any, root: Path, tenant: str, settings: dict[str, int]) -> ManagedPressureLedger:
    """Seed valid private upload history before supervised mixed pressure begins."""
    values = _settings(settings)
    if not root.is_absolute() or root.resolve(strict=True) != root or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tenant):
        raise ValueError("Managed pressure ledger requires an exact private root and tenant")
    records = application.get_operational_record_store()
    if not isinstance(records, PostgresOperationalRecordStore):
        raise ValueError("Managed pressure ledger requires the real Postgres operational store")
    database = _database_name(records.database_url)
    receipts = PostgresUploadReceiptStore(database_url=records.database_url)
    async with receipts._session() as session:
        if await session.scalar(text("SELECT current_database()")) != database:
            raise ValueError("Managed pressure ledger received a different database connection")
        if await session.scalar(select(func.count()).select_from(UploadReceiptModel)):
            raise ValueError("Managed pressure ledger requires no existing upload receipts")
        now = float(await session.scalar(select(func.extract("epoch", func.clock_timestamp()))))

    upload_root = root / "workspaces" / tenant / "pressure_uploads"
    if upload_root.resolve() != upload_root:
        raise ValueError("Managed pressure ledger upload path must stay within the private workspace")
    upload_root.mkdir(mode=0o700, parents=True)
    image = _image()
    history = values["history_per_state"]
    expired, deleting, pinned = [], [], []
    for _ in range(history):
        item, _ = await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 3_600)
        expired.append(item)
        await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 14_400)
        item, _ = await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 7_200)
        lock = UploadBatchLock(upload_root, item.batch_id)
        try:
            if not lock.acquire() or await receipts.claim_deletion(item, now + 9_000, set()) is None:
                raise RuntimeError("Could not seed an owned, fenced upload deletion")
            deleting.append(item)
        finally:
            lock.close()
        item, source = await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 7_200)
        output = root / "workspaces" / tenant / "pressure_outputs"
        accepted = _Attempt.create(tenant, _plan(source, output))
        locator = await accepted.admit(records)
        if not await records.cancel_dispatch(locator.job_id, tenant):
            raise RuntimeError("Could not consume and drain the historical submission identity")
        pinned.append(item)
    if set(await cleanup_correlated_batches(receipts, upload_root, now + 5_400, set())) != {item.batch_id for item in expired}:
        raise RuntimeError("Could not seed the expected expired upload tombstones")

    due, _ = await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 7_200)
    materials, fixture = _materials(root / "pressure-materials", image, values["descriptor_regions"])
    source_item, source = await _stage(receipts, upload_root, tenant, [("image.png", image)], now, now + 14_400)
    materials_item, material_root = await _stage(receipts, upload_root, tenant, materials, now, now + 14_400)
    primary_plan = _plan(source, root / "workspaces" / tenant / "pressure_outputs", material_root / "materials.json")
    secondary_tenant = "pressure_" + uuid.uuid4().hex
    secondary_root = root / "workspaces" / secondary_tenant
    secondary_source = secondary_root / "inputs"
    secondary_source.mkdir(mode=0o700, parents=True)
    (secondary_source / "image.png").write_bytes(image)
    secondary_plan = _plan(secondary_source, secondary_root / "outputs")
    secondary = [_Attempt.create(secondary_tenant, secondary_plan) for _ in range(values["submissions"] - 3)]
    return ManagedPressureLedger(
        records,
        receipts,
        upload_root,
        now,
        {
            **fixture,
            "live_history": history,
            "expired_history": history,
            "deleting_history": history,
            "pinned_history": history,
            "consumed_history": history,
            "ready_due": 1,
        },
        [_Attempt.create(tenant, primary_plan) for _ in range(3)],
        secondary,
        _Attempt.create(secondary_tenant, secondary_plan) if len(secondary) == 2 else None,
        deleting,
        due,
        pinned,
        (source_item, materials_item),
    )
