"""Versioned V6 depth products must survive complete retained-parent replay."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import tifffile

from tests.lux_depth_v5.test_pipeline import execute
from transformation_portal.ingest.canonical_json import canonicalize_json
from transformation_portal.lux_depth_v4.color_runtime import COLOR_PROCESSING_MODULES
from transformation_portal.lux_depth_v6.__main__ import main
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.evidence import verify_artifacts, verify_execution_evidence
from transformation_portal.lux_depth_v6.pipeline import run
from transformation_portal.lux_depth_v6.plan import (
    DEPTH_PLAN_SCHEMA,
    GradePlan,
    LuxDepthV6Request,
    OutputLimits,
    depth_recipe,
    digest,
    prepare,
)
from transformation_portal.lux_depth_v6.source import SourceLimits

pytestmark = pytest.mark.unit


@pytest.fixture(name="parent")
def fixture_parent(request_case):
    return execute(request_case).output_root


def request(parent, output, **kwargs):
    return LuxDepthV6Request(parent, output, depth_maps=DepthMapRecipe(), **kwargs)


_REGIONAL = "transformation_portal.lux_depth_v5.regional_exposure"


@pytest.mark.parametrize("cms", [False, True])
@pytest.mark.parametrize(
    "refinement", ["bilinear", "guided_bilinear_v3", "guided_bilinear_v4", "guided_bilinear_v5", "guided_bilinear_v6"]
)
def test_historical_depth_inventory_is_readable_but_cannot_authorize_work(parent, tmp_path, refinement, cms):
    prepared = prepare(LuxDepthV6Request(parent, tmp_path / "old", depth_maps=DepthMapRecipe(refinement)))
    payload = prepared.plan.to_payload()
    processing = payload["processing"]
    modules = processing["modules"]
    del modules[_REGIONAL]
    if not cms:
        del processing["color_preparation"]
        for module in COLOR_PROCESSING_MODULES:
            del modules[module]
        if refinement in ("guided_bilinear_v5", "guided_bilinear_v6"):
            # These recipes were introduced after CMS. Their early parsers
            # allowed this shape, but no legitimate writer produced it.
            with pytest.raises(ValueError, match="inventory differs"):
                GradePlan(canonicalize_json(payload))
            return
        modules[_REGIONAL] = "a" * 64
        with pytest.raises(ValueError, match="inventory differs"):
            GradePlan(canonicalize_json(payload))
        del modules[_REGIONAL]
    raw = canonicalize_json(payload)
    historical = GradePlan(raw)
    assert historical.canonical_bytes == raw
    assert historical.sha256 == digest(raw)
    assert historical.to_payload() == payload
    with pytest.raises(ValueError, match="processing identity"):
        run(replace(prepared, plan=historical))
    with pytest.raises(ValueError, match="processing identity"):
        verify_artifacts(prepared.output_root, historical, prepared.source, [], checkpoint=lambda: None, completed=True)
    assert not prepared.output_root.exists()
    for name in list(modules):
        saved = modules.pop(name)
        with pytest.raises(ValueError, match="inventory differs"):
            GradePlan(canonicalize_json(payload))
        modules[name] = saved
    modules["extra"] = "a" * 64
    with pytest.raises(ValueError, match="inventory differs"):
        GradePlan(canonicalize_json(payload))


@pytest.mark.parametrize("mutation", ["missing", "extra", "malformed", "missing_cms", "partial_cms"])
@pytest.mark.parametrize("refinement", ["guided_bilinear_v7", "guided_bilinear_v8"])
def test_regional_plan_requires_complete_current_inventory(parent, tmp_path, mutation, refinement):
    recipe = DepthMapRecipe(refinement)
    payload = prepare(LuxDepthV6Request(parent, tmp_path / "regional", depth_maps=recipe)).plan.to_payload()
    processing = payload["processing"]
    modules = processing["modules"]
    if mutation == "missing":
        del modules[_REGIONAL]
    elif mutation == "extra":
        modules["extra"] = "a" * 64
    elif mutation == "malformed":
        modules[_REGIONAL] = "x" * 64
    elif mutation == "missing_cms":
        del processing["color_preparation"]
        for name in COLOR_PROCESSING_MODULES:
            del modules[name]
    else:
        del modules[sorted(COLOR_PROCESSING_MODULES)[0]]
    with pytest.raises(ValueError, match="inventory differs|SHA256"):
        GradePlan(canonicalize_json(payload))


def test_depth_plan_products_and_shared_photographic_alignment(parent, tmp_path):
    prepared = prepare(request(parent, tmp_path / "v6"))
    plan = prepared.plan.to_payload()
    assert plan["schema"] == DEPTH_PLAN_SCHEMA
    assert plan["depth_maps"] == DepthMapRecipe().to_payload()
    assert "transformation_portal.lux_depth_v6.depth_maps" in plan["processing"]["modules"]
    result = run(prepared)
    verified = verify_execution_evidence(result.output_root, source_root=parent, expected_plan_sha256=result.plan_sha256)
    root = result.output_root / "input-0000"
    photo = json.loads((root / "photograph.json").read_bytes())
    depth = json.loads((root / "depth.json").read_bytes())
    assert photo["schema"] == "tp.lux.graded_photograph.v2"
    assert photo["reconstruction"]["refinement"] == "guided_bilinear_v4"
    assert photo["depth_maps"]["path"] == "input-0000/depth.json"
    assert photo["reconstruction"]["aligned_content_sha256"] == depth["reconstruction"]["aligned_content_sha256"]
    native = np.load(root / "native-depth.npy", allow_pickle=False)
    upstream = np.load(parent / "input-0000/native-depth.npy", allow_pickle=False)
    assert native.tobytes() == upstream.tobytes()
    assert list(native.shape) == plan["source"]["images"][0]["native_shape"]
    relative = np.load(root / "relative-depth.npy", allow_pickle=False)
    assert list(relative.shape) == plan["source"]["images"][0]["shape"]
    assert tifffile.imread(root / "depth-relative.tif").tobytes() == relative.tobytes()
    assert not (root / "metric-depth-m.npy").exists()
    assert verified.to_payload()["production_acceptance"] == "not_established"


@pytest.mark.parametrize("filename", ["relative-depth.npy", "depth-valid.npy", "native-depth.npy", "depth.json"])
def test_rehashed_depth_products_still_require_semantic_replay(parent, tmp_path, filename):
    result = run(prepare(request(parent, tmp_path / "v6")))
    path = result.output_root / "input-0000" / filename
    path.write_bytes(path.read_bytes() + b"altered")
    completion = json.loads(result.evidence_path.read_bytes())
    record = next(item for item in completion["artifacts"] if item["path"] == f"input-0000/{filename}")
    record.update(size_bytes=path.stat().st_size, sha256=digest(path.read_bytes()))
    result.evidence_path.write_bytes(canonicalize_json(completion))
    with pytest.raises(ValueError, match="semantic replay"):
        verify_execution_evidence(result.output_root, source_root=parent)


def test_depth_recipe_geometry_and_code_are_frozen_before_output(parent, tmp_path):
    prepared = prepare(request(parent, tmp_path / "v6"))
    for mutation in ("geometry", "implementation"):
        payload = prepared.plan.to_payload()
        if mutation == "geometry":
            payload["source"]["images"][0]["native_shape"] = [14, 14]
        else:
            payload["processing"]["modules"]["transformation_portal.lux_depth_v6.depth_maps"] = "0" * 64
        with pytest.raises(ValueError, match="identity changed"):
            run(replace(prepared, plan=GradePlan(canonicalize_json(payload))))
        assert not prepared.output_root.exists()
    payload = prepared.plan.to_payload()
    del payload["depth_maps"]
    with pytest.raises(ValueError, match="closed"):
        GradePlan(canonicalize_json(payload))


def test_opt_in_depth_has_separate_output_reservation(parent, tmp_path):
    # Enough for the legacy fixture (plan/completion + preview), but not the
    # additional depth PNG pair, native maps, TIFF and descriptor reservation.
    base = prepare(LuxDepthV6Request(parent, tmp_path / "legacy"))
    from transformation_portal.lux_depth_v5.preview import MAX_PREVIEW_BYTES
    from transformation_portal.lux_depth_v6.plan import MAX_PLAN_BYTES

    pixels = np.prod(base.plan.to_payload()["source"]["images"][0]["shape"])
    legacy_bytes = int(2 * MAX_PLAN_BYTES + pixels * 48 + MAX_PREVIEW_BYTES + 2 * 1024**2)
    prepare(LuxDepthV6Request(parent, tmp_path / "legacy", output_limits=OutputLimits(max_output_bytes=legacy_bytes)))
    with pytest.raises(ValueError, match="reservation"):
        prepare(request(parent, tmp_path / "depth", output_limits=OutputLimits(max_output_bytes=legacy_bytes)))


def test_default_plan_and_product_inventory_stay_legacy(parent, tmp_path):
    prepared = prepare(LuxDepthV6Request(parent, tmp_path / "legacy"))
    assert prepared.plan.to_payload()["schema"] == "tp.lux.grade.plan.v1"
    assert "depth_maps" not in prepared.plan.to_payload()
    result = run(prepared)
    assert not (result.output_root / "input-0000/depth.json").exists()
    assert (
        json.loads((result.output_root / "input-0000/photograph.json").read_bytes())["schema"] == "tp.lux.graded_photograph.v1"
    )


@pytest.mark.parametrize("budget", ["output", "memory"])
def test_native_grid_reservation_is_independent_of_master_size(parent, tmp_path, budget):
    payload = prepare(request(parent, tmp_path / "v6")).plan.to_payload()
    # Adversarial plan admission: a tiny master must not conceal a large native
    # allocation. Such geometry would also fail the later retained-source bind.
    payload["source"]["images"][0]["native_shape"] = [4096, 4096]
    if budget == "output":
        payload["limits"]["max_output_bytes"] = 100 * 1024**2
    else:
        payload["source"]["limits"]["memory_mib"] = 512
    with pytest.raises(ValueError, match="reservation|memory admission"):
        GradePlan(canonicalize_json(payload))


def test_cli_depth_plan_execution_verify_and_recipe_guard(parent, tmp_path, capsys):
    arguments = ["--input-dir", str(parent), "--output-dir", str(tmp_path / "cli")]
    assert main([*arguments, "--depth-maps", "--plan"]) == 0
    raw = capsys.readouterr().out.strip().encode()
    assert GradePlan(raw).to_payload()["depth_maps"] == {
        "schema": "tp.lux.depth_maps.v1",
        "refinement": "guided_bilinear_v4",
    }
    assert main([*arguments, "--depth-maps"]) == 0
    capsys.readouterr()
    assert main([*arguments, "--verify", "--expected-plan-sha256", digest(raw)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert main([*arguments, "--depth-refinement", "bilinear", "--plan"]) == 1
    assert "requires --depth-maps" in capsys.readouterr().err
    assert main([*arguments, "--verify", "--depth-maps"]) == 1
    assert "recorded depth recipe" in capsys.readouterr().err


@pytest.mark.parametrize(
    "refinement,schema",
    [
        ("guided_bilinear_v5", "tp.lux.depth_maps.v2"),
        ("guided_bilinear_v6", "tp.lux.depth_maps.v3"),
        ("guided_bilinear_v7", "tp.lux.depth_maps.v4"),
        ("guided_bilinear_v8", "tp.lux.depth_maps.v5"),
    ],
)
def test_cli_detail_recipe_binds_surface_and_exposure_through_replay(parent, tmp_path, capsys, refinement, schema):
    target = tmp_path / "detail"
    arguments = ["--input-dir", str(parent), "--output-dir", str(target)]
    options = ["--depth-maps", "--depth-refinement", refinement]
    assert main([*arguments, *options, "--plan"]) == 0
    raw = capsys.readouterr().out.strip().encode()
    plan = GradePlan(raw).to_payload()
    recipe = plan["depth_maps"]
    assert recipe["schema"] == schema
    assert recipe == DepthMapRecipe(refinement).to_payload()
    assert recipe["surface"]["minimum_edge_fraction"] == 0.1
    assert recipe["exposure"]["noise_ulps"] == 8
    assert type(recipe["exposure"]["noise_ulps"]) is int
    for invalid in (
        {"schema": "tp.lux.depth_maps.v1", "refinement": refinement},
        {**recipe, "refinement": "guided_bilinear_v4"},
        {**recipe, "surface": {**recipe["surface"], "minimum_edge_fraction": 0.05}},
        {**recipe, "exposure": {**recipe["exposure"], "noise_ulps": 8.0}},
    ):
        with pytest.raises(ValueError):
            GradePlan(canonicalize_json({**plan, "depth_maps": invalid}))
    if refinement == "guided_bilinear_v6":
        guard = recipe["spatial_guard"]
        assert guard["lag_divisor"] == 7
        for change in ({"abstain_above_ratio": 1.0}, {"lag_divisor": 7.0}, {"extra": True}):
            altered = {**recipe, "spatial_guard": {**guard, **change}}
            with pytest.raises(ValueError):
                GradePlan(canonicalize_json({**plan, "depth_maps": altered}))
    else:
        assert "spatial_guard" not in recipe
    if refinement == "guided_bilinear_v8":
        guard = recipe["regional_guard"]
        for key in ("regional_guard", "surface"):
            altered = {**recipe, key: {**recipe[key], "extra": True}}
            with pytest.raises(ValueError, match="recipe"):
                GradePlan(canonicalize_json({**plan, "depth_maps": altered}))
        assert guard["method"] == "connected_native_stable_exposure_v13"
        assert guard["transition"] == "monotone_run_full_flanks_v3"
        assert guard["interior_transition_support"] == "minimum_interior_rise_fraction_quiet_flank_taper"
        assert guard["incomplete_run_veto"] == "missing_rise_over_local_variation_quiet_flank_taper"
        assert guard["coherent_line"] == "full_valid_count_retained_jump_moments_rms_weight"
        assert guard["extended_run_flank"] == "nearest_double_radius_endpoint_excess_over_interior_slope"
        assert guard["coherence_balance"] == "energy_weighted_quiet_or_balanced_flanks"
        assert guard["step_confidence"] == "maximum_short_extended_plateau_or_coherent_edge"
        assert guard["fallback_unsupported_energy"] == [0.4, 0.5]
        assert guard["sparse_step_support"] == "complete_5x5_three_eight_connected_samples_v2"
        assert guard["plateau_support"] == "quiet_endpoints_and_distinct_local_interiors"
        assert guard["plateau_boundary_density"] == [0.125, 0.25]
        assert guard["plateau_excess_fraction"] == [0.01, 0.02]
        assert guard["plateau_span"] == [0.5, 0.75]
        assert guard["isolated_in_range"] == "complete_eight_neighbors_step_and_center_only"
        assert guard["isolated_tail"] == "complete_eight_neighbors_opposite_plane_smoothstep_v1"
        assert guard["tail_ratio"] == [1.0, 2.0]
        assert guard["tail_separation_fraction"] == [0.5, 1.0]
        assert guard["second_lag_step_fade"] == [0.5, 1.0]
        assert guard["regional_range_interval"] == [0.08, 0.12]
        assert "regional_maximum_range" not in guard
        assert guard["regional_support"] == "complete_window_smooth_range_quartile_bands"
        transition = recipe["surface"]["transition_guard"]
        assert transition["method"] == "ordered_scanlines_connected_edge_assignments_v8"
        assert transition["transverse_order"] == "respect_unopposed_supported_native_runs"
        assert transition["mixed_boundary"] == "turn_against_resolved_transverse_neighbor"
        assert transition["seam_rounds"] == 2
        assert transition["anchor_halo_pixels"] == 1
        assert transition["corner_anchor"] == "fully_guided_turn_with_retained_uniform_neighbor"
        assert transition["final_order"] == "recheck_both_axes_then_bilinear_unresolved_footprints"
        assert transition["maximum_veto_rounds"] == 4
        assert transition["crossing_guard"] == "four_connected_adjacent_scanline_anchors"
        low, high = guard["prediction_fraction"]
        assert 0 < low < high <= 1
    elif refinement == "guided_bilinear_v7":
        assert recipe["surface"]["transition_guard"] == "monotone_native_footprint_v1"
        assert "transformation_portal.lux_depth_v5.regional_exposure" in plan["processing"]["modules"]
        guard = recipe["regional_guard"]
        for change in ({"minimum_samples": 1}, {"window_radius_divisor": 64.0}, {"extra": True}):
            altered = {**recipe, "regional_guard": {**guard, **change}}
            with pytest.raises(ValueError):
                GradePlan(canonicalize_json({**plan, "depth_maps": altered}))
    else:
        assert "regional_guard" not in recipe
    assert not target.exists()
    assert main([*arguments, *options]) == 0
    assert json.loads(capsys.readouterr().out)["plan_sha256"] == digest(raw)
    root = target / "input-0000"
    assert json.loads((root / "depth.json").read_bytes())["reconstruction"]["recipe"] == recipe
    assert json.loads((root / "photograph.json").read_bytes())["depth_maps"]["recipe"] == recipe
    assert (root / "native-depth.npy").read_bytes() == (parent / "input-0000/native-depth.npy").read_bytes()
    assert main([*arguments, "--verify", "--expected-plan-sha256", digest(raw)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True


@pytest.mark.parametrize(
    "filename,policy_digest",
    [
        ("initial_v8_policy.json", "a864efb3bf0913583ada95865afa7a19aade91e64f3da9ce04a4c53825eea583"),
        ("cddb23b9_v8_policy.json", "4f63ddd260632042a1d5e88627a719fdec3a94b5e061257a702651f00dc04ad4"),
        ("a82691de_v8_policy.json", "6e3ae7ff43b80e713916e8b39ccd63a75f450a2e0578074e2f54cb684f29c7b6"),
        ("ee5a3b89_v8_policy.json", "263713925e642c28bfc37ee6de205eed82aab794d14e00a8969191d59bfbfab2"),
        ("1cf4b8e4_v8_policy.json", "a8c09bf7ae4d23ad9d4e166ba0f84f37f410a715a3afa92f9bffd9726131649f"),
        ("fd3b94ed_v8_policy.json", "6c73875a9d5ba2353819e26d81cb79b3c6ef832822f1550ad601b8e1b08f2657"),
        ("fdf079d4_v8_policy.json", "f36228e59b2f05761526072400d0d1464e537007079112cb6778e6b86f62f12f"),
        ("35026905_v8_policy.json", "795436b15949666c4e09b7fb2bc30bf48945ac664d273a334dc9dba44a3ffda1"),
        ("6855c77e_v8_policy.json", "86a27fb814cad5fed2981cb9c0153e9dfb91cb5c80a857d4a8eef4fce7163bb7"),
        ("1df711e0_v8_policy.json", "43f2f9b52536d8349addde97dfff4ba1827cd83321c3cdae0a63260038be1529"),
        ("d854a44d_v8_policy.json", "c00022d44c9043f16dc281c53b4a20bd1b14679dc11694373ccc080fd7829050"),
        ("7a20e64a_v8_policy.json", "d6b9a0f9a5244efd3bfd84340a36f27bbdfafd29b8c56fd929c96f8422b54f63"),
    ],
)
def test_archived_v8_policy_is_read_only_even_with_current_processing_hashes(parent, tmp_path, filename, policy_digest):
    prepared = prepare(LuxDepthV6Request(parent, tmp_path / "current", depth_maps=DepthMapRecipe("guided_bilinear_v8")))
    payload = prepared.plan.to_payload()
    fixture = Path(__file__).parents[1] / "fixtures/lux_depth_v6" / filename
    payload["depth_maps"] = json.loads(fixture.read_bytes())
    assert digest(canonicalize_json(payload["depth_maps"])) == policy_digest
    raw = canonicalize_json(payload)
    historical = GradePlan(raw)
    assert historical.canonical_bytes == raw
    assert historical.to_payload() == payload
    assert historical.sha256 == digest(raw)
    assert historical.sha256 != prepared.plan.sha256
    with pytest.raises(ValueError, match="closed V6 depth map recipe"):
        depth_recipe(historical.to_payload())
    with pytest.raises(ValueError, match="closed V6 depth map recipe"):
        run(replace(prepared, plan=historical))
    with pytest.raises(ValueError, match="closed V6 depth map recipe"):
        verify_artifacts(prepared.output_root, historical, prepared.source, [], checkpoint=lambda: None, completed=True)
    assert not prepared.output_root.exists()

    with pytest.raises(ValueError, match="canonical"):
        GradePlan(raw + b"\n")
    missing = historical.to_payload()
    del missing["processing"]["modules"]["transformation_portal.lux_depth_v5.surface_continuity"]
    with pytest.raises(ValueError, match="inventory differs"):
        GradePlan(canonicalize_json(missing))
    for section, key, value in (
        ("regional_guard", "minimum_ordered_fraction", 0.5),
        ("exposure", "noise_ulps", 8.0),
        ("surface", "extra", True),
    ):
        changed = historical.to_payload()
        changed["depth_maps"][section][key] = value
        with pytest.raises(ValueError, match="closed V6 depth map recipe"):
            GradePlan(canonicalize_json(changed))


def test_stable_processing_and_receipts_cannot_cross_recipe_boundaries(parent, tmp_path):
    v7, v8 = [
        prepare(LuxDepthV6Request(parent, tmp_path / label, depth_maps=DepthMapRecipe("guided_bilinear_" + label)))
        for label in ("v7", "v8")
    ]
    older, stable = v7.plan.to_payload(), v8.plan.to_payload()
    assert older["source"] == stable["source"]
    assert v7.plan.sha256 != v8.plan.sha256
    added = {
        "transformation_portal.lux_depth_v5.stable_exposure",
        "transformation_portal.lux_depth_v5.surface_continuity",
    }
    assert set(stable["processing"]["modules"]) - set(older["processing"]["modules"]) == added
    for left, right in ((older, stable), (stable, older)):
        with pytest.raises(ValueError, match="inventory differs"):
            GradePlan(canonicalize_json({**left, "processing": right["processing"]}))
    for name in added:
        altered = v8.plan.to_payload()
        altered["processing"]["modules"][name] = "0" * 64
        with pytest.raises(ValueError, match="identity changed"):
            run(replace(v8, plan=GradePlan(canonicalize_json(altered))))
        assert not v8.output_root.exists()
        del altered["processing"]["modules"][name]
        with pytest.raises(ValueError, match="inventory differs"):
            GradePlan(canonicalize_json(altered))
    for key in ("prediction_fraction", "center_percentile_interval"):
        altered = v8.plan.to_payload()
        altered["depth_maps"]["regional_guard"][key] = 0
        with pytest.raises(ValueError, match="recipe"):
            GradePlan(canonicalize_json(altered))
    results = [run(v7), run(v8)]
    descriptor = "input-0000/photograph.json"
    photos = [(result.output_root / descriptor).read_bytes() for result in results]
    assert [json.loads(raw)["reconstruction"]["schema"] for raw in photos] == [
        "tp.lux.depth_reconstruction.v5",
        "tp.lux.depth_reconstruction.v6",
    ]
    for result, swapped in zip(results, reversed(photos)):
        (result.output_root / descriptor).write_bytes(swapped)
        completion = json.loads(result.evidence_path.read_bytes())
        record = next(a for a in completion["artifacts"] if a["path"] == descriptor)
        record.update(size_bytes=len(swapped), sha256=digest(swapped))
        result.evidence_path.write_bytes(canonicalize_json(completion))
        with pytest.raises(ValueError, match="semantic replay"):
            verify_execution_evidence(result.output_root, source_root=parent)


def test_stable_native_scratch_is_reserved_only_for_the_opt_in_recipe(parent, tmp_path):
    for label in ("v7", "v8"):
        recipe = DepthMapRecipe("guided_bilinear_" + label)
        payload = prepare(LuxDepthV6Request(parent, tmp_path / label, depth_maps=recipe)).plan.to_payload()
        payload["source"]["images"][0]["native_shape"] = [1008, 1008]
        payload["source"]["limits"]["memory_mib"] = 512
        if label == "v8":
            with pytest.raises(ValueError, match="memory admission"):
                GradePlan(canonicalize_json(payload))
        else:
            assert GradePlan(canonicalize_json(payload)).to_payload() == payload


@pytest.mark.parametrize("recipe", [DepthMapRecipe(), DepthMapRecipe("guided_bilinear_v8")])
def test_depth_execution_is_byte_identical(parent, tmp_path, recipe):
    one = run(prepare(LuxDepthV6Request(parent, tmp_path / "one", depth_maps=recipe)))
    two = run(prepare(LuxDepthV6Request(parent, tmp_path / "two", depth_maps=recipe)))
    for path in one.output_root.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (two.output_root / path.relative_to(one.output_root)).read_bytes()


@pytest.mark.parametrize("depth_maps", [None, DepthMapRecipe()])
def test_verifier_applies_tighter_caller_memory_to_replay_before_loading_parent(parent, tmp_path, monkeypatch, depth_maps):
    from transformation_portal.lux_depth_v6 import evidence

    result = run(prepare(LuxDepthV6Request(parent, tmp_path / "v6", depth_maps=depth_maps)))

    def unexpected_parent_load(*args, **kwargs):
        pytest.fail("Caller replay limits must fail before parent loading or reconstruction")

    monkeypatch.setattr(evidence, "prepare_source", unexpected_parent_load)
    with pytest.raises(ValueError, match="memory admission"):
        verify_execution_evidence(result.output_root, source_root=parent, source_limits=SourceLimits(memory_mib=128))


def test_completion_writer_and_verifier_share_one_bound_beyond_the_plan_decoder(parent, tmp_path, monkeypatch):
    """LN-2: a GradePlan-admitted batch can write >1 MiB of evidence; its own verifier must read it."""
    from transformation_portal.core.execution_plan import MAX_PLAN_BODY_BYTES
    from transformation_portal.lux_depth_v6 import evidence

    result = run(prepare(request(parent, tmp_path / "v6")))
    completion = json.loads(result.evidence_path.read_bytes())
    per_image = [record for record in completion["artifacts"] if record["path"].startswith("input-0000/")]
    records = [record for record in completion["artifacts"] if "/" not in record["path"]]
    for index in range(1024):
        records += [{**record, "path": record["path"].replace("input-0000", f"input-{index:04d}")} for record in per_image]
    scaled = {**completion, "artifacts": sorted(records, key=lambda item: item["path"]), "input_count": 1024}
    large = canonicalize_json(scaled)
    assert MAX_PLAN_BODY_BYTES < len(large) <= evidence.MAX_COMPLETION_BYTES
    assert evidence.decode_completion(large) == scaled
    assert evidence.encode_completion(scaled) == large

    seen = []
    decode = evidence.decode_completion

    def spy(raw):
        seen.append(raw)
        return decode(raw)

    monkeypatch.setattr(evidence, "decode_completion", spy)
    verified = verify_execution_evidence(result.output_root, source_root=parent)
    assert seen[0] == result.evidence_path.read_bytes()
    assert verified.to_payload() == completion

    monkeypatch.setattr(evidence, "MAX_COMPLETION_BYTES", len(large) - 1)
    with pytest.raises(ValueError, match="completion evidence exceeds its byte limit"):
        decode(large)
    monkeypatch.setattr(evidence, "MAX_COMPLETION_BYTES", result.evidence_path.stat().st_size - 1)
    with pytest.raises(ValueError, match="completion evidence exceeds its byte limit"):
        run(prepare(request(parent, tmp_path / "refused")))
    assert not (tmp_path / "refused" / "evidence.json").exists()
