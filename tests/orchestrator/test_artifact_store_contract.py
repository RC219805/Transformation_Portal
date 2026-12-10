"""Phase 4 - shared contract tests for every ``ArtifactStore`` backend.

Local backend is always included. The S3 backend also runs by default
against a ``moto`` mock so the contract is exercised end-to-end without
a live AWS / MinIO endpoint; setting ``TP_TEST_S3_URL`` +
``TP_TEST_S3_BUCKET`` switches the same suite to a real S3-compatible
endpoint, mirroring the Phase 1.B Postgres and Phase 2.B Redis
patterns. The fixture builds a per-test ``prefix`` so parallel runs
(pytest-xdist) and shared-tenant buckets coexist without colliding on
keys.

Coverage:

- ``write_bytes`` and ``write_file`` round-trip + ``head`` returns
  the same fingerprint.
- ``open_bytes`` streams the body in chunks; reassembly equals the
  written bytes.
- ``list_for_job`` returns sorted entries with metadata.
- ``presign_get`` preserves response-header overrides on S3 while
  local storage keeps orchestrator streaming.
- ``check_ready`` probes local writability and S3 bucket access.
- Path-traversal validation rejects ``..``, absolute paths, empty
  job_ids — preserving the pre-Phase-4 guarantees.
- ``delete`` (single + entire-job) and the resulting absence.
- Fingerprint contract: ``ok`` for small files,
  ``skipped_size`` for files above the bounded limit.
- The Phase 4 Merkle helper (``compute_artifact_merkle_root``)
  produces the same root for both backends given the same artifacts.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import threading
import time
import uuid
from pathlib import Path
from typing import AsyncIterator
from urllib.parse import parse_qs, urlparse

import pytest
import pytest_asyncio

from transformation_portal.lux_depth_v3.artifact_manager import compute_artifact_merkle_root
from transformation_portal.orchestrator.artifact_store import (
    ArtifactNotFoundError,
    ArtifactPathValidationError,
    ArtifactStore,
    ArtifactStoreError,
)
from transformation_portal.orchestrator.artifact_store import local as local_artifact_store_module
from transformation_portal.orchestrator.artifact_store.local import LocalArtifactStore

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_S3_URL_ENV = "TP_TEST_S3_URL"
_S3_BUCKET_ENV = "TP_TEST_S3_BUCKET"
_BAD_JOB_IDS = [
    "../escape",
    "/absolute",
    "nested/job",
    "nested\\job",
    "\x00bad",
    ".",
    "..",
]


async def test_local_default_root_honors_explicit_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    configured_root = tmp_path / "configured-artifacts"
    monkeypatch.setenv("TP_ARTIFACT_LOCAL_ROOT", str(configured_root))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "ignored-state"))

    store = LocalArtifactStore()

    try:
        assert store.root_dir == configured_root.resolve()
    finally:
        await store.reset()
        await store.close()


async def test_local_default_root_prefers_xdg_state_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state_root = tmp_path / "state"
    monkeypatch.delenv("TP_ARTIFACT_LOCAL_ROOT", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(state_root))

    store = LocalArtifactStore()

    try:
        assert store.root_dir == (state_root / "transformation-portal" / "artifacts").resolve()
    finally:
        await store.reset()
        await store.close()


async def test_local_default_root_uses_platform_tempdir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("TP_ARTIFACT_LOCAL_ROOT", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setattr(local_artifact_store_module.tempfile, "gettempdir", lambda: str(tmp_path))

    store = LocalArtifactStore()

    try:
        assert store.root_dir == (tmp_path / "transformation-portal-artifacts").resolve()
    finally:
        await store.reset()
        await store.close()


def _have_moto() -> bool:
    try:
        import boto3  # noqa: F401
        import moto  # noqa: F401
    except ImportError:
        return False
    return True


def _have_live_s3() -> bool:
    return bool(os.getenv(_S3_URL_ENV, "").strip() and os.getenv(_S3_BUCKET_ENV, "").strip())


def _available_backends() -> list[str]:
    backends = ["local"]
    if _have_live_s3() or _have_moto():
        backends.append("s3")
    return backends


@pytest.fixture(params=_available_backends())
def backend(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest_asyncio.fixture
async def store(backend: str, tmp_path) -> AsyncIterator[ArtifactStore]:
    """Yield a freshly-reset ``ArtifactStore`` for the parameterized backend.

    The S3 branch prefers a live endpoint when ``TP_TEST_S3_URL`` is set;
    otherwise it spins up a ``moto`` mock so the contract is exercised in
    every CI lane. Per-test ``key_prefix`` isolates parallel cases and
    shared-tenant buckets.
    """
    if backend == "local":
        instance: ArtifactStore = LocalArtifactStore(root_dir=tmp_path / "artifacts")
        try:
            yield instance
        finally:
            await instance.reset()
            await instance.close()
        return

    if backend != "s3":
        raise RuntimeError(f"unknown backend {backend!r}")

    try:
        from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore
    except ImportError:
        pytest.skip("S3 backend not importable (boto3 likely missing)")

    prefix = f"tp/test/{uuid.uuid4().hex[:12]}"
    if _have_live_s3():
        instance = S3ArtifactStore(
            bucket=os.environ[_S3_BUCKET_ENV],
            prefix=prefix,
            endpoint_url=os.environ[_S3_URL_ENV],
        )
        await instance.reset()
        try:
            yield instance
        finally:
            await instance.reset()
            await instance.close()
        return

    # Mocked S3 via moto. ``mock_aws`` patches boto3 globally inside the
    # context, so the store's lazy ``boto3.client("s3")`` returns the mock.
    try:
        import boto3
        from moto import mock_aws
    except ImportError:
        pytest.skip("moto not available; install dev extras to exercise the S3 branch")

    previous_env = {key: os.environ.get(key) for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")}
    os.environ.update(
        AWS_ACCESS_KEY_ID="test",
        AWS_SECRET_ACCESS_KEY="test",
        AWS_DEFAULT_REGION="us-east-1",
    )
    with mock_aws():
        bucket = f"tp-test-{uuid.uuid4().hex[:8]}"
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket=bucket)
        instance = S3ArtifactStore(
            bucket=bucket,
            prefix=prefix,
            region_name="us-east-1",
        )
        try:
            yield instance
        finally:
            await instance.reset()
            await instance.close()
    for key, value in previous_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# ---------------------------------------------------------------------------
# write_bytes / head / open_bytes
# ---------------------------------------------------------------------------


async def test_write_then_head_returns_matching_metadata(store: ArtifactStore) -> None:
    meta = await store.write_bytes("job-a", "outputs/result.json", b'{"ok": true}')
    assert meta.relative_path == "outputs/result.json"
    assert meta.size_bytes == 12
    assert meta.content_type == "application/json"
    assert meta.fingerprint_status == "ok"
    assert meta.sha256_hex is not None and len(meta.sha256_hex) == 64

    head = await store.head("job-a", "outputs/result.json")
    assert head.relative_path == meta.relative_path
    assert head.size_bytes == meta.size_bytes
    assert head.content_type == meta.content_type
    assert head.sha256_hex == meta.sha256_hex
    assert head.fingerprint_status == "ok"


async def test_explicit_content_type_round_trips_through_head_and_list(store: ArtifactStore) -> None:
    content_type = "application/vnd.transformation-portal.test+json"
    meta = await store.write_bytes(
        "job-content-type",
        "outputs/payload.bin",
        b'{"ok": true}',
        content_type=content_type,
    )
    assert meta.content_type == content_type

    head = await store.head("job-content-type", "outputs/payload.bin")
    assert head.content_type == content_type

    listed = await store.list_for_job("job-content-type")
    assert [item.content_type for item in listed] == [content_type]


async def test_open_bytes_round_trip(store: ArtifactStore) -> None:
    body = b"deterministic-bytes-" * 200
    await store.write_bytes("job-b", "outputs/log.txt", body)
    stream = await store.open_bytes("job-b", "outputs/log.txt")
    chunks: list[bytes] = []
    async for chunk in stream:
        chunks.append(chunk)
    assert b"".join(chunks) == body


async def test_write_file_round_trip_without_materializing_body(
    store: ArtifactStore,
    tmp_path: Path,
) -> None:
    body = b"file-backed-artifact-" * 512
    source = tmp_path / "source.bin"
    source.write_bytes(body)

    meta = await store.write_file(
        "job-file",
        "outputs/source.bin",
        source,
        content_type="application/vnd.tp.test",
    )

    assert meta.relative_path == "outputs/source.bin"
    assert meta.size_bytes == len(body)
    assert meta.content_type == "application/vnd.tp.test"
    assert meta.fingerprint_status == "ok"
    assert meta.sha256_hex is not None and len(meta.sha256_hex) == 64

    head = await store.head("job-file", "outputs/source.bin")
    assert head == meta

    stream = await store.open_bytes("job-file", "outputs/source.bin")
    chunks: list[bytes] = []
    async for chunk in stream:
        chunks.append(chunk)
    assert b"".join(chunks) == body


async def test_write_file_raises_on_missing_source(store: ArtifactStore, tmp_path: Path) -> None:
    with pytest.raises(ArtifactNotFoundError):
        await store.write_file("job-file-missing", "outputs/missing.bin", tmp_path / "missing.bin")


async def test_presign_get_backend_contract(store: ArtifactStore) -> None:
    await store.write_bytes("job-presign", "outputs/payload.txt", b"payload")

    url = await store.presign_get(
        "job-presign",
        "outputs/payload.txt",
        expires_seconds=120,
        content_type="text/plain",
        content_disposition='attachment; filename="payload.txt"',
        cache_control="no-store",
    )

    if store.backend == "local":
        assert url is None
    else:
        assert isinstance(url, str)
        assert url.startswith("http")
        assert "outputs%2Fpayload.txt" not in url
        query = parse_qs(urlparse(url).query)
        assert query["response-content-type"] == ["text/plain"]
        assert query["response-content-disposition"] == ['attachment; filename="payload.txt"']
        assert query["response-cache-control"] == ["no-store"]


async def test_check_ready_contract(store: ArtifactStore) -> None:
    await store.check_ready()


def test_store_contract_requires_readiness_override() -> None:
    class MissingReadyStore(ArtifactStore):
        @property
        def backend(self) -> str:
            return "missing-ready"

        async def head(self, job_id: str, relative_path: str):  # noqa: ANN201, ARG002
            raise ArtifactNotFoundError("missing")

        async def open_bytes(self, job_id: str, relative_path: str) -> AsyncIterator[bytes]:  # noqa: ARG002
            async def _stream() -> AsyncIterator[bytes]:
                if job_id and relative_path:
                    return
                yield b""

            return _stream()

        async def list_for_job(self, job_id: str):  # noqa: ANN201, ARG002
            return []

        async def write_bytes(
            self, job_id: str, relative_path: str, body: bytes, *, content_type=None
        ):  # noqa: ANN201, ARG002
            raise ArtifactStoreError("not implemented")

        async def write_file(
            self, job_id: str, relative_path: str, source_path: Path, *, content_type=None
        ):  # noqa: ANN201, ARG002
            raise ArtifactStoreError("not implemented")

        async def delete(self, job_id: str, relative_path: str | None = None) -> int:  # noqa: ARG002
            return 0

        async def reset(self) -> None:
            return None

    assert MissingReadyStore.__abstractmethods__ == frozenset({"check_ready"})


async def test_open_bytes_raises_on_missing(store: ArtifactStore) -> None:
    with pytest.raises(ArtifactNotFoundError):
        gen = await store.open_bytes("job-missing", "nope.txt")
        async for _chunk in gen:
            pass


async def test_head_raises_on_missing(store: ArtifactStore) -> None:
    with pytest.raises(ArtifactNotFoundError):
        await store.head("job-missing", "nope.txt")


# ---------------------------------------------------------------------------
# Path-traversal validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "../escape.txt",
        "outputs/../../etc/passwd",
        "/absolute/path",
        "",
        "\x00null-byte",
        "back\\slash.txt",
    ],
)
async def test_path_traversal_rejected(store: ArtifactStore, bad_path: str) -> None:
    with pytest.raises(ArtifactPathValidationError):
        await store.write_bytes("job-trav", bad_path, b"x")


async def test_empty_job_id_rejected(store: ArtifactStore) -> None:
    with pytest.raises(ArtifactPathValidationError):
        await store.write_bytes("", "outputs/x.txt", b"x")


@pytest.mark.parametrize("bad_job_id", _BAD_JOB_IDS)
@pytest.mark.parametrize(
    "operation",
    [
        "write_bytes",
        "head",
        "open_bytes",
        "list_for_job",
        "delete_single",
        "delete_job",
    ],
)
async def test_bad_job_ids_rejected_for_every_public_method(
    store: ArtifactStore,
    bad_job_id: str,
    operation: str,
) -> None:
    with pytest.raises(ArtifactPathValidationError):
        if operation == "write_bytes":
            await store.write_bytes(bad_job_id, "outputs/x.txt", b"x")
        elif operation == "head":
            await store.head(bad_job_id, "outputs/x.txt")
        elif operation == "open_bytes":
            stream = await store.open_bytes(bad_job_id, "outputs/x.txt")
            async for _chunk in stream:
                pass
        elif operation == "list_for_job":
            await store.list_for_job(bad_job_id)
        elif operation == "delete_single":
            await store.delete(bad_job_id, "outputs/x.txt")
        elif operation == "delete_job":
            await store.delete(bad_job_id)
        else:  # pragma: no cover - parametrization guard
            raise AssertionError(f"unexpected operation {operation!r}")


async def test_local_symlinked_job_directory_escape_rejected(tmp_path) -> None:
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        os.symlink(outside, root / "job-link")
    except (AttributeError, NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink unavailable on this platform: {exc}")

    store = LocalArtifactStore(root_dir=root)
    with pytest.raises(ArtifactPathValidationError):
        await store.write_bytes("job-link", "outputs/x.txt", b"x")


async def test_local_list_and_bulk_delete_skip_symlink_escape(tmp_path) -> None:
    root = tmp_path / "artifacts"
    outside = tmp_path / "outside"
    job_root = root / "job-link-file"
    outside.mkdir()
    job_root.mkdir(parents=True)
    outside_file = outside / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")
    try:
        os.symlink(outside_file, job_root / "escape.txt")
    except (AttributeError, NotImplementedError, OSError) as exc:
        pytest.skip(f"symlink unavailable on this platform: {exc}")

    store = LocalArtifactStore(root_dir=root)
    assert await store.list_for_job("job-link-file") == []
    assert await store.delete("job-link-file") == 0
    assert outside_file.read_text(encoding="utf-8") == "secret"


# ---------------------------------------------------------------------------
# list_for_job
# ---------------------------------------------------------------------------


async def test_list_for_job_sorts_by_relative_path(store: ArtifactStore) -> None:
    await store.write_bytes("job-l", "z/last.txt", b"z")
    await store.write_bytes("job-l", "a/first.txt", b"a")
    await store.write_bytes("job-l", "m/mid.txt", b"m")

    listed = await store.list_for_job("job-l")
    assert [item.relative_path for item in listed] == [
        "a/first.txt",
        "m/mid.txt",
        "z/last.txt",
    ]


async def test_list_for_job_orders_by_relative_path_string_not_path_components(store: ArtifactStore) -> None:
    """ORCH-05: ``scene/`` beside ``scene.json`` must list in string order on every backend."""
    for relative_path in ("scene/depth.png", "scene.json", "scene-preview.png", "scene 2/x.png"):
        await store.write_bytes("job-order", relative_path, b"x")

    listed = [item.relative_path for item in await store.list_for_job("job-order")]
    assert listed == ["scene 2/x.png", "scene-preview.png", "scene.json", "scene/depth.png"]


async def test_artifact_store_keeps_filenames_with_trailing_spaces_distinct(store: ArtifactStore) -> None:
    plain = "bag/data/asset.txt"
    spaced = "bag/data/asset.txt "
    first = await store.write_bytes("job-bag", plain, b"plain")
    second = await store.write_bytes("job-bag", spaced, b"spaced")

    assert [item.relative_path for item in await store.list_for_job("job-bag")] == [plain, spaced]
    assert (await store.head("job-bag", plain)).sha256_hex == first.sha256_hex
    assert (await store.head("job-bag", spaced)).sha256_hex == second.sha256_hex
    assert first.sha256_hex != second.sha256_hex


async def test_list_for_job_empty_when_no_writes(store: ArtifactStore) -> None:
    assert await store.list_for_job("ghost-job") == []


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


async def test_delete_single_artifact(store: ArtifactStore) -> None:
    await store.write_bytes("job-d", "a.txt", b"a")
    await store.write_bytes("job-d", "b.txt", b"b")
    deleted = await store.delete("job-d", "a.txt")
    assert deleted == 1
    listed = await store.list_for_job("job-d")
    assert [item.relative_path for item in listed] == ["b.txt"]


async def test_delete_single_missing_returns_zero(store: ArtifactStore) -> None:
    assert await store.delete("job-d", "missing.txt") == 0


async def test_delete_entire_job(store: ArtifactStore) -> None:
    await store.write_bytes("job-bulk", "a.txt", b"a")
    await store.write_bytes("job-bulk", "subdir/b.txt", b"b")
    await store.write_bytes("job-bulk", "subdir/nested/c.txt", b"c")

    deleted = await store.delete("job-bulk")
    assert deleted == 3
    assert await store.list_for_job("job-bulk") == []


async def test_s3_bulk_delete_raises_on_per_key_errors() -> None:
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    class ErroringBulkDeleteClient:
        def list_objects_v2(self, **_kwargs):
            return {
                "Contents": [{"Key": "tp/test/jobs/job-bulk/a.txt"}],
                "IsTruncated": False,
            }

        def delete_objects(self, **_kwargs):
            return {
                "Errors": [{"Key": "tp/test/jobs/job-bulk/a.txt", "Code": "AccessDenied"}],
                "Deleted": [],
            }

    store = S3ArtifactStore(bucket="bucket", prefix="tp/test", client=ErroringBulkDeleteClient())
    with pytest.raises(ArtifactStoreError, match="S3 delete_objects failed"):
        await store.delete("job-bulk")


async def test_s3_bulk_delete_wraps_listing_failure_in_artifact_store_error() -> None:
    """ORCH-06: a failing listing inside bulk delete raises the store's own error, as list_for_job does."""
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    class ListingFailure(Exception):
        pass

    class FailingListClient:
        def list_objects_v2(self, **_kwargs):
            raise ListingFailure("NoSuchBucket")

        def delete_objects(self, **_kwargs):
            pytest.fail("nothing may be deleted when the listing failed")

    store = S3ArtifactStore(bucket="bucket", prefix="tp/test", client=FailingListClient())
    with pytest.raises(ArtifactStoreError, match="S3 list_objects_v2 failed") as caught:
        await store.delete("job-bulk")
    assert isinstance(caught.value.__cause__, ListingFailure)
    with pytest.raises(ArtifactStoreError, match="S3 list_objects_v2 failed"):
        await store.list_for_job("job-bulk")


async def test_s3_bulk_delete_wraps_request_level_delete_failure_in_artifact_store_error() -> None:
    """ORCH-06: a ``delete_objects`` call that raises is wrapped like its per-key ``Errors`` are."""
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    class DeleteRequestFailure(Exception):
        pass

    class FailingDeleteClient:
        def list_objects_v2(self, **_kwargs):
            return {
                "Contents": [{"Key": "tp/test/jobs/job-bulk/a.txt"}, {"Key": "tp/test/jobs/job-bulk/b.txt"}],
                "IsTruncated": False,
            }

        def delete_objects(self, **_kwargs):
            raise DeleteRequestFailure("AccessDenied")

    store = S3ArtifactStore(bucket="bucket", prefix="tp/test", client=FailingDeleteClient())
    with pytest.raises(ArtifactStoreError, match="S3 delete_objects failed for 2 keys under tp/test") as caught:
        await store.delete("job-bulk")
    assert isinstance(caught.value.__cause__, DeleteRequestFailure)


async def test_s3_bulk_delete_counts_confirmed_deletions() -> None:
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    class PartialBulkDeleteClient:
        def list_objects_v2(self, **_kwargs):
            return {
                "Contents": [
                    {"Key": "tp/test/jobs/job-bulk/a.txt"},
                    {"Key": "tp/test/jobs/job-bulk/b.txt"},
                ],
                "IsTruncated": False,
            }

        def delete_objects(self, **_kwargs):
            return {
                "Errors": [],
                "Deleted": [{"Key": "tp/test/jobs/job-bulk/a.txt"}],
            }

    store = S3ArtifactStore(bucket="bucket", prefix="tp/test", client=PartialBulkDeleteClient())
    assert await store.delete("job-bulk") == 1


async def test_s3_list_for_job_skips_invalid_external_keys() -> None:
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    class InvalidKeyListClient:
        def __init__(self) -> None:
            self.head_keys: list[str] = []

        def list_objects_v2(self, **_kwargs):
            return {
                "Contents": [
                    {"Key": "tp/test/jobs/job-external/valid.txt"},
                    {"Key": "tp/test/jobs/job-external/../escape.txt"},
                    {"Key": "tp/test/jobs/job-external/back\\slash.txt"},
                    {"Key": "tp/test/jobs/job-external/sub/../../escape.txt"},
                ],
                "IsTruncated": False,
            }

        def head_object(self, **kwargs):
            key = kwargs["Key"]
            self.head_keys.append(key)
            if key != "tp/test/jobs/job-external/valid.txt":
                raise AssertionError(f"invalid key should not be headed: {key}")
            return {
                "ContentLength": 999_999_999,
                "ContentType": "text/plain",
            }

    client = InvalidKeyListClient()
    store = S3ArtifactStore(bucket="bucket", prefix="tp/test", client=client)

    listed = await store.list_for_job("job-external")

    assert [item.relative_path for item in listed] == ["valid.txt"]
    assert client.head_keys == ["tp/test/jobs/job-external/valid.txt"]


async def test_local_content_type_sidecar_mutations_are_serialized(tmp_path, monkeypatch) -> None:
    store = LocalArtifactStore(root_dir=tmp_path / "artifacts")
    original_load = store._load_content_types  # noqa: SLF001 - targeted concurrency regression
    active_lock = threading.Lock()
    active_loads = 0
    max_active_loads = 0

    def slow_load(normalized_job_id: str) -> dict[str, str]:
        nonlocal active_loads, max_active_loads
        with active_lock:
            active_loads += 1
            max_active_loads = max(max_active_loads, active_loads)
        try:
            time.sleep(0.05)
            return original_load(normalized_job_id)
        finally:
            with active_lock:
                active_loads -= 1

    monkeypatch.setattr(store, "_load_content_types", slow_load)

    await asyncio.gather(
        *(
            store.write_bytes(
                "job-sidecar-race",
                f"outputs/{index}.bin",
                b"x",
                content_type=f"application/vnd.tp.race-{index}",
            )
            for index in range(4)
        )
    )

    assert max_active_loads == 1
    listed = await store.list_for_job("job-sidecar-race")
    assert [item.content_type for item in listed] == [
        "application/vnd.tp.race-0",
        "application/vnd.tp.race-1",
        "application/vnd.tp.race-2",
        "application/vnd.tp.race-3",
    ]


# ---------------------------------------------------------------------------
# Merkle parity with the Phase 4 helper
# ---------------------------------------------------------------------------


async def test_merkle_root_matches_phase4_helper(store: ArtifactStore) -> None:
    """``compute_artifact_merkle_root`` works directly on the store's
    metadata so backends produce a deterministic Merkle root from the
    same input bytes."""
    await store.write_bytes("job-merkle", "a.txt", b"alpha")
    await store.write_bytes("job-merkle", "b.txt", b"beta")
    await store.write_bytes("job-merkle", "c.txt", b"gamma")

    listed = await store.list_for_job("job-merkle")
    artifact_index = [
        {"relative_path": meta.relative_path, "sha256": meta.sha256_hex} for meta in listed if meta.sha256_hex is not None
    ]
    assert len(artifact_index) == 3
    root = compute_artifact_merkle_root(artifact_index)
    assert isinstance(root, str)
    assert len(root) == 64
    # Deterministic across backends because the helper sorts by
    # ``relative_path`` before concatenating sha256 bytes.
    # Re-list-and-recompute must produce the same root.
    again = await store.list_for_job("job-merkle")
    again_index = [
        {"relative_path": meta.relative_path, "sha256": meta.sha256_hex} for meta in again if meta.sha256_hex is not None
    ]
    assert compute_artifact_merkle_root(again_index) == root


# ---------------------------------------------------------------------------
# Fingerprint contract: skipped_size for large files
# ---------------------------------------------------------------------------


async def test_fingerprint_skipped_when_oversized(store: ArtifactStore, monkeypatch) -> None:
    """Files larger than ``ARTIFACT_FINGERPRINT_MAX_BYTES`` must report
    ``fingerprint_status='skipped_size'`` without reading the bytes."""
    from transformation_portal.portal import job_artifacts as job_artifacts_module

    # Lower the cap so the test body stays small and fast.
    monkeypatch.setattr(job_artifacts_module, "ARTIFACT_FINGERPRINT_MAX_BYTES", 16)
    # Both backends import the cap directly; patch both shims so the
    # patched value is observed regardless of which backend is parametrized.
    from transformation_portal.orchestrator.artifact_store import local as local_module
    from transformation_portal.orchestrator.artifact_store import s3 as s3_module

    monkeypatch.setattr(local_module, "ARTIFACT_FINGERPRINT_MAX_BYTES", 16)
    monkeypatch.setattr(s3_module, "ARTIFACT_FINGERPRINT_MAX_BYTES", 16)

    body = b"x" * 32  # twice the (patched) cap
    meta = await store.write_bytes("job-big", "big.bin", body)
    assert meta.size_bytes == 32
    assert meta.fingerprint_status == "skipped_size"
    assert meta.sha256_hex is None

    head = await store.head("job-big", "big.bin")
    assert head.fingerprint_status == "skipped_size"
    assert head.sha256_hex is None


@pytest.mark.parametrize("operation", ["head", "list_for_job"])
@pytest.mark.parametrize(
    "head_size,get_size,body_size,oversize_chunk,read_error,expected_status,expected_bytes_read",
    [
        (16, 16, 16, False, False, "ok", 16),
        (8, 128, 128, False, False, "skipped_size", 0),
        (8, 4, 4, False, False, "unavailable", 0),
        (16, None, 16, False, False, "ok", 16),
        (16, None, 128, False, False, "skipped_size", 17),
        (8, 8, 128, False, False, "skipped_size", 17),
        (16, 16, 8, False, False, "unavailable", 8),
        (16, None, 128, True, False, "skipped_size", 128),
        (16, 16, 16, False, True, "unavailable", 0),
        (16, -1, 16, False, False, "unavailable", 0),
        (16, True, 16, False, False, "unavailable", 0),
    ],
)
async def test_s3_fingerprint_bounds_actual_get_body(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    head_size: int,
    get_size: int | None,
    body_size: int,
    oversize_chunk: bool,
    read_error: bool,
    expected_status: str,
    expected_bytes_read: int,
) -> None:
    from transformation_portal.orchestrator.artifact_store import s3 as s3_module

    monkeypatch.setattr(s3_module, "ARTIFACT_FINGERPRINT_MAX_BYTES", 16)

    class ObservedBody(io.BytesIO):
        bytes_read = 0
        read_sizes: list[int]

        def __init__(self) -> None:
            super().__init__(b"x" * body_size)
            self.read_sizes = []

        def read(self, size: int = -1) -> bytes:
            self.read_sizes.append(size)
            if read_error:
                raise OSError("injected stream failure")
            chunk = super().read(-1 if oversize_chunk else size)
            self.bytes_read += len(chunk)
            return chunk

    body = ObservedBody()

    class SnapshotClient:
        def head_object(self, **_kwargs):
            return {"ContentLength": head_size, "ContentType": "application/octet-stream"}

        def get_object(self, **_kwargs):
            return {"Body": body, **({"ContentLength": get_size} if get_size is not None else {})}

        def list_objects_v2(self, **_kwargs):
            return {"Contents": [{"Key": "tp/artifacts/jobs/job/artifact.bin"}]}

    store = s3_module.S3ArtifactStore(bucket="audit", client=SnapshotClient())
    if operation == "head":
        metadata = await store.head("job", "artifact.bin")
    else:
        metadata = (await store.list_for_job("job"))[0]
    assert body.closed
    assert metadata.size_bytes == head_size
    assert metadata.fingerprint_status == expected_status
    assert metadata.sha256_hex == (hashlib.sha256(b"x" * body_size).hexdigest() if expected_status == "ok" else None)
    assert body.bytes_read == expected_bytes_read
    assert all(0 < size <= 17 for size in body.read_sizes)


async def test_s3_head_downloads_each_stored_version_once(store: ArtifactStore) -> None:
    """Looking an unchanged object up again must not pull its bytes through the host again."""
    if store.backend != "s3":
        pytest.skip("S3-only: the local store has no remote body to download")
    from collections import Counter

    client = await store._get_client()  # noqa: SLF001 - observe the real request stream
    calls: Counter[str] = Counter()
    client.meta.events.register("before-call.s3", lambda model, **_kwargs: calls.update([model.name]))

    written = await store.write_bytes("job-memo", "preview.png", b"1" * 4096)
    assert await store.head("job-memo", "preview.png") == written
    assert calls["GetObject"] == 1  # the fingerprint is still an observation of the stored bytes

    calls.clear()
    for _ in range(3):
        assert await store.head("job-memo", "preview.png") == written
    assert await store.list_for_job("job-memo") == [written]
    assert calls["HeadObject"] == 4
    assert calls["GetObject"] == 0

    # A rewrite is a new stored version, even at the same size: observe it again.
    rewritten = await store.write_bytes("job-memo", "preview.png", b"2" * 4096)
    assert rewritten.sha256_hex != written.sha256_hex
    calls.clear()
    assert await store.head("job-memo", "preview.png") == rewritten
    assert calls["GetObject"] == 1


class _VersionedS3Client:
    """One object whose stored version can be swapped between requests."""

    def __init__(self, *, identified: bool = True) -> None:
        self.identified = identified
        self.stored = ("v1", b"a" * 8)
        self.replace_before_next_get: tuple[str, bytes] | None = None
        self.gets = 0

    def _describe(self) -> dict:
        name, body = self.stored
        described = {"ContentLength": len(body), "ContentType": "application/octet-stream"}
        if self.identified:
            described.update(ETag=f'"{name}"', LastModified=f"written-{name}")
        return described

    def head_object(self, **_kwargs):
        return self._describe()

    def get_object(self, **_kwargs):
        self.gets += 1
        if self.replace_before_next_get is not None:
            self.stored, self.replace_before_next_get = self.replace_before_next_get, None
        return {**self._describe(), "Body": io.BytesIO(self.stored[1])}


async def test_s3_remembered_fingerprint_is_bound_to_the_version_that_was_hashed() -> None:
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    def sha(body: bytes) -> str:
        return hashlib.sha256(body).hexdigest()

    client = _VersionedS3Client()
    store = S3ArtifactStore(bucket="audit", client=client)

    assert (await store.head("job", "artifact.bin")).sha256_hex == sha(b"a" * 8)
    assert (await store.head("job", "artifact.bin")).sha256_hex == sha(b"a" * 8)
    assert client.gets == 1

    # Rewritten between HeadObject (still naming v2) and GetObject (already v3):
    # the bytes hashed were v3's, so nothing may be remembered for v2.
    client.stored = ("v2", b"b" * 8)
    client.replace_before_next_get = ("v3", b"c" * 8)
    assert (await store.head("job", "artifact.bin")).sha256_hex == sha(b"c" * 8)
    assert client.gets == 2
    assert (await store.head("job", "artifact.bin")).sha256_hex == sha(b"c" * 8)
    assert client.gets == 2  # HeadObject now names v3, the version that was hashed

    client.stored = ("v2", b"b" * 8)
    observed = await store.head("job", "artifact.bin")
    assert (observed.sha256_hex, observed.fingerprint_status) == (sha(b"b" * 8), "ok")
    assert client.gets == 3


async def test_s3_fingerprint_is_never_remembered_without_a_version_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformation_portal.orchestrator.artifact_store import s3 as s3_module

    anonymous = _VersionedS3Client(identified=False)
    store = s3_module.S3ArtifactStore(bucket="audit", client=anonymous)
    for expected_gets in (1, 2):
        assert (await store.head("job", "artifact.bin")).fingerprint_status == "ok"
        assert anonymous.gets == expected_gets

    # The memory is bounded: the least recently used object is observed again.
    monkeypatch.setattr(s3_module, "_FINGERPRINT_MEMO_ENTRIES", 2)
    client = _VersionedS3Client()
    store = s3_module.S3ArtifactStore(bucket="audit", client=client)
    for name in ("one.bin", "two.bin", "three.bin", "three.bin", "one.bin"):
        assert (await store.head("job", name)).fingerprint_status == "ok"
    assert client.gets == 4
    assert len(store._fingerprints) == 2  # noqa: SLF001 - the bound is the regression


async def test_s3_fingerprint_closes_body_on_cancellation() -> None:
    from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

    started = threading.Event()
    released = threading.Event()

    class BlockingBody:
        closed = False

        def read(self, _size: int) -> bytes:
            started.set()
            released.wait(timeout=2)
            return b""

        def close(self) -> None:
            self.closed = True
            released.set()

    body = BlockingBody()

    class Client:
        def head_object(self, **_kwargs):
            return {"ContentLength": 1}

        def get_object(self, **_kwargs):
            return {"ContentLength": 1, "Body": body}

    store = S3ArtifactStore(bucket="audit", client=Client())
    task = asyncio.create_task(store.head("job", "artifact.bin"))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert body.closed
    finally:
        released.set()
        await asyncio.gather(task, return_exceptions=True)
