import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from transformation_portal.photographic_delivery import managed_pressure as pressure
from transformation_portal.photographic_delivery import qualification as offline

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+asyncpg://127.0.0.1:5432/tp_production",
        "postgresql+asyncpg://localhost:5432/tp_pressure_test",
        "postgresql+asyncpg://192.0.2.2:5432/tp_pressure_test",
        "postgresql+asyncpg://127.0.0.1/tp_pressure_test",
        "postgresql+asyncpg://127.0.0.1:5432/tp_pressure_test?host=localhost",
    ],
)
def test_database_guard_requires_explicit_local_test_identity(monkeypatch, url):
    monkeypatch.setenv("TP_MANAGED_QUALIFICATION_DATABASE_URL", url)

    with pytest.raises(ValueError, match="loopback|dedicated"):
        pressure._database_url()


def test_database_guard_accepts_literal_loopback_and_separate_test_db(monkeypatch):
    monkeypatch.setenv("TP_MANAGED_QUALIFICATION_DATABASE_URL", "postgresql+asyncpg://[::1]:15432/tp_pressure_test")

    url = pressure._database_url()

    assert (url.host, url.port, url.database) == ("::1", 15432, "tp_pressure_test")


@pytest.mark.parametrize("name,value", [("history_per_state", 0), ("descriptor_regions", 257), ("submissions", 4)])
def test_pressure_workload_requires_bounded_explicit_settings(name, value):
    settings = {"history_per_state": 1, "descriptor_regions": 256, "submissions": 5, name: value}

    with pytest.raises(ValueError, match=name):
        pressure._settings(settings)


def _baseline(reasons=()):
    return {
        "scratch_reservation_bytes": offline.GIB,
        "config": {
            "scratch_bytes": 24 * offline.GIB,
            "interactive_scratch_bytes": 2 * offline.GIB,
            "scratch_floor_bytes": 2 * offline.GIB,
        },
        "blocking_reasons": list(reasons),
    }


def test_storage_combines_roles_on_same_filesystem_and_adds_pressure_reserve(tmp_path, monkeypatch):
    publication = tmp_path / "minio"
    publication.mkdir()
    monkeypatch.setattr(pressure.shutil, "disk_usage", lambda path: SimpleNamespace(free=5 * offline.GIB))

    storage = pressure._pressure_storage(_baseline(), tmp_path, publication)

    assert storage["scratch_reservation_bytes"] == offline.GIB + pressure.FIXTURE_RESERVE_BYTES
    assert storage["blocking_reasons"] == ["physical_scratch_headroom"]
    assert storage["filesystems"] == [
        {
            "device": tmp_path.stat().st_dev,
            "roles": ["output", "publication"],
            "free_bytes": 5 * offline.GIB,
            "required_bytes": 5 * offline.GIB + pressure.FIXTURE_RESERVE_BYTES,
            "deficit_bytes": pressure.FIXTURE_RESERVE_BYTES,
        }
    ]


@pytest.mark.parametrize("reasons,preflight_only", [((), True), (("physical_memory_headroom",), False)])
def test_companion_preserves_preflight_gate_and_writes_separate_report(tmp_path, monkeypatch, reasons, preflight_only):
    monkeypatch.setenv("TP_MANAGED_QUALIFICATION_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:5432/tp_pressure_test")
    monkeypatch.setattr(pressure, "_checkout", lambda: {"base_commit": "a" * 40, "base_tree": "b" * 40})
    monkeypatch.setattr(pressure, "_implementation", lambda: {"managed_pressure.py": "c" * 64})
    monkeypatch.setattr(pressure.shutil, "disk_usage", lambda path: SimpleNamespace(free=12 * offline.GIB))
    output = tmp_path / "run"
    manifest = tmp_path / "manifest.json"
    offline._write_json(manifest, {"fixture": "pressure"})

    def preflight(_manifest: Path, directory: Path, _identity: str, **options):
        assert options["preflight_only"] and options["concurrent_thumbnails"] and options["repeats"] == 1
        directory.mkdir()
        offline._write_json(directory / "qualification.json", {"schema": pressure.managed.SCHEMA})
        return _baseline(reasons)

    async def database():
        return {"empty_before_run": True}

    monkeypatch.setattr(pressure.managed, "qualify", preflight)
    monkeypatch.setattr(pressure, "_database_preflight", database)
    monkeypatch.setattr(pressure.managed, "_run_process", lambda *args, **kwargs: pytest.fail("Preflight launched worker"))

    report = pressure.qualify_pressure(
        manifest,
        output,
        "0" * 64,
        canonical_plan=tmp_path / "plan.json",
        canonical_bindings=tmp_path / "bindings.json",
        s3_publication_root=tmp_path,
        s3_container="tp-native-canonical-minio-fixture",
        history_per_state=1,
        preflight_only=preflight_only,
    )

    assert report["status"] == ("blocked" if reasons else "planned")
    assert report["blocking_reasons"] == list(reasons)
    assert report["managed_profile_qualification"] == "not_established"
    assert offline._read_json(output / "pressure.json", 16 * offline.MIB) == report
    assert offline._read_json(output / "qualification.json", 1024)["schema"] == pressure.managed.SCHEMA
    assert not (output / "specification.json").exists()


def _pressure_spec():
    return {
        "pressure": {"history_per_state": 1, "descriptor_regions": 256, "submissions": 5},
        "provider": "canonical-s3",
        "scenario": "success",
        "repeats": 1,
        "concurrent_inspection": True,
        "concurrent_thumbnails": True,
        "pressure_implementation": pressure._implementation(),
        "runtime": {"test": "runtime"},
        "service_namespace": "fixture",
        "s3_publication_root": "/unused",
    }


@pytest.mark.parametrize("phase", ["_worker", "_verify"])
def test_pressure_child_rejects_changed_spec_before_configuration_or_verification(tmp_path, monkeypatch, phase):
    spec = _pressure_spec()
    digest = pressure.managed._specification_sha256(spec)
    path = tmp_path / "specification.json"
    offline._write_json(path, {**spec, "pressure": {**spec["pressure"], "submissions": 8}})
    for hook in ("_configure_worker", "_verify"):
        monkeypatch.setattr(pressure.managed, hook, lambda *args, **kwargs: pytest.fail("Changed specification was used"))

    with pytest.raises(ValueError, match="specification differs from its bound digest"):
        getattr(pressure, phase)(path, digest)

    assert set(tmp_path.iterdir()) == {path}


def test_pressure_supervisor_rejects_changed_spec_before_launch_or_writes(tmp_path, monkeypatch):
    spec = _pressure_spec()
    digest = pressure.managed._specification_sha256(spec)
    path = tmp_path / "specification.json"
    offline._write_json(path, {**spec, "service_namespace": "changed"})
    monkeypatch.setattr(pressure.managed.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("Unexpected child"))

    with pytest.raises(ValueError, match="specification differs from its bound digest"):
        pressure.managed._run_process(
            tmp_path, "_worker", memory_limit=12 * offline.GIB, scratch_limit=offline.GIB, specification_sha256=digest
        )

    assert set(tmp_path.iterdir()) == {path}


def test_pressure_worker_configures_provider_and_records_the_same_parsed_specification(tmp_path, monkeypatch):
    spec = _pressure_spec()
    digest = pressure.managed._specification_sha256(spec)
    path = tmp_path / "specification.json"
    offline._write_json(path, spec)
    original_read_json = offline._read_json
    reads = []

    def read_once(candidate, maximum):
        assert candidate == path and not reads
        parsed = original_read_json(candidate, maximum)
        reads.append(parsed)
        return parsed

    environment = {}
    worker = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: worker))
    monkeypatch.setattr(pressure.managed.signal, "pthread_sigmask", lambda *_args: set())
    monkeypatch.setattr(offline, "_read_json", read_once)
    monkeypatch.setattr(pressure.managed, "os", SimpleNamespace(environ=environment))
    monkeypatch.setattr(pressure.managed, "_database_url", lambda: "fixture")
    services = dict(zip(pressure.managed._SERVICE_ENV, ("redis", "endpoint", "bucket", "key", "password")))
    monkeypatch.setattr(pressure.managed, "_canonical_services", lambda: services)
    monkeypatch.setattr(pressure.managed, "runtime_identity", lambda: spec["runtime"])

    async def run(root, validated_spec):
        assert root == tmp_path
        assert validated_spec is reads[0]
        assert environment["TP_ARTIFACT_PREFIX"] == "tp/managed-qualification/fixture"
        assert environment["TP_PHOTO_REVIEW_S3_PUBLICATION_ROOT"] == "/unused"
        return {}

    monkeypatch.setattr(pressure, "_pressure_run", run)
    pressure._worker(path, digest)

    assert reads == [spec]
    assert (
        original_read_json(tmp_path / "managed-result.json", pressure.managed.MAX_REPORT_BYTES)["specification_sha256"]
        == digest
    )


def test_pressure_verifier_rejects_a_result_from_another_spec_before_provider_read(tmp_path, monkeypatch):
    spec = _pressure_spec()
    digest = pressure.managed._specification_sha256(spec)
    path = tmp_path / "specification.json"
    offline._write_json(path, spec)
    offline._write_json(tmp_path / "managed-result.json", {"specification_sha256": "f" * 64})
    monkeypatch.setattr(pressure.managed, "runtime_identity", lambda: spec["runtime"])
    monkeypatch.setattr(
        pressure.managed, "_verify_canonical_inventory", lambda *args: pytest.fail("Mismatched result reached the provider")
    )

    with pytest.raises(ValueError, match="result differs from its bound qualification specification"):
        pressure._verify(path, digest)

    assert not (tmp_path / "verification.json").exists()


def test_pressure_verifier_rechecks_implementation_after_verifying(tmp_path, monkeypatch):
    spec = _pressure_spec()
    digest = pressure.managed._specification_sha256(spec)
    path = tmp_path / "specification.json"
    offline._write_json(path, spec)

    def verify(specification, *, validated_spec):
        assert specification == path and validated_spec == spec
        monkeypatch.setattr(pressure, "_implementation", lambda: {})

    monkeypatch.setattr(pressure.managed, "_verify", verify)

    with pytest.raises(ValueError, match="implementation changed during verification"):
        pressure._verify(path, digest)
