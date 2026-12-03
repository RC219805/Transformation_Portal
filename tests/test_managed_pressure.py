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
