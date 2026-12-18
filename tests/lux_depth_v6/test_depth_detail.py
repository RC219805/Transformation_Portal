"""Opt-in V6 reconstruction must separate geometric detail from edit strength."""

from dataclasses import replace

import numpy as np
import pytest

from tests.lux_depth_v5.test_pipeline import execute
from tests.lux_depth_v6.test_depth_maps import scene as step_scene
from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5.photography import enhance_master_v5
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.evidence import verify_execution_evidence
from transformation_portal.lux_depth_v6.pipeline import run
from transformation_portal.lux_depth_v6.plan import LuxDepthV6Request, prepare
from transformation_portal.lux_depth_v6.reconstruction import reconstruct_depth_baseline

pytestmark = pytest.mark.unit


def _reconstruct(master, evidence, proxy):
    config = {"depth": {"precision": "fp32", "refinement": "guided_bilinear"}, "strength": 0.25, "clarity": 0.0}
    return reconstruct_depth_baseline(master, evidence, proxy, config, DepthMapRecipe("guided_bilinear_v5"))


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("width", [8, 56], ids=["sub_percentile", "wide_control"])
def test_near_and_far_rails_remain_distinct_from_their_walls(target, width):
    # Sample the same scene at native pixel centers. Both narrow rails occupy
    # less than 1% each, so the legacy p1/p99 derivative loses both extremes.
    pixels = np.full((64, 2016, 3), 0.4, np.float32)
    pixels[:, 1008:] = 0.6
    pixels[:, 504 : 504 + width] = 0.1
    pixels[:, 1512 : 1512 + width] = 0.9
    master = ImageMaster(pixels, "a" * 64, 16)
    proxy = create_proxy(master, target)
    x = (np.arange(target) + 0.5) * master.shape[1] / target
    native = np.full(proxy.transform.padded_shape, 10, np.float32)
    native[:, x >= 1008] = 20
    native[:, (x >= 504) & (x < 504 + width)] = 5
    native[:, (x >= 1512) & (x < 1512 + width)] = 25
    height, _ = proxy.transform.resized_shape
    assert height < native.shape[0]
    native[height:] = 1e30  # Padding must not influence the range or the response.
    evidence = build_depth_evidence(native, np.zeros_like(native, bool), proxy, master.source_sha256)
    before = evidence.content_hash()
    _, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    near, wall, back, far = aligned.relative_depth[32, [504 + width // 2, 400, 1400, 1512 + width // 2]]
    assert 0 <= near < wall < back < far <= 1
    assert aligned.valid_mask.all()
    assert receipt["depth_response"]["depth_applied"] is True
    assert evidence.native_depth.tobytes() == native.tobytes()
    assert evidence.content_hash() == before


@pytest.mark.parametrize("level", [1e-6, 10, 1e6])
@pytest.mark.parametrize("signal", ["constant", "one_ulp", "near_flat"])
def test_negligible_native_contrast_cannot_drive_exposure(level, signal):
    master, original, proxy = step_scene()
    native = np.full(original.shape, level, np.float32)
    if signal == "one_ulp":
        native[:, 14:] = np.nextafter(np.float32(level), np.float32(np.inf))
    elif signal == "near_flat":
        native[:, 14:] *= 1.0001
    evidence = build_depth_evidence(native, original.sky_mask, proxy, master.source_sha256)
    baseline, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    assert aligned.valid_mask.all()
    assert receipt["depth_response"]["depth_applied"] is False
    assert receipt["native_signal"]["reason"] == "insufficient_native_spread"
    assert receipt["native_signal"]["weight"] == receipt["depth_response"]["strength"] == 0
    assert receipt["strength"] == 0.25
    assert baseline.pixels.tobytes() == master.pixels.tobytes()


@pytest.mark.parametrize("level", [1e-6, 10, 1e6])
def test_one_percent_step_drives_less_exposure_than_a_strong_step(level):
    master, original, proxy = step_scene()

    def gain(ratio):
        native = np.full(original.shape, level, np.float32)
        native[:, 14:] *= ratio
        evidence = build_depth_evidence(native, original.sky_mask, proxy, master.source_sha256)
        baseline, receipt, _, _ = _reconstruct(master, evidence, proxy)
        assert receipt["depth_response"]["depth_applied"] is True
        return baseline.pixels[28, 16, 0] / master.pixels[28, 16, 0]

    assert 1 < gain(1.01) < gain(2) <= np.exp2(0.25) + 1e-6


@pytest.mark.parametrize(
    "level",
    [np.nextafter(np.float32(0), np.float32(1)), 1.1, np.nextafter(np.float32(np.inf), np.float32(0))],
)
def test_flat_depth_at_sky_boundary_is_stable_across_float32_range(level):
    master, original, proxy = step_scene(shape=(81, 150))
    sky = original.sky_mask.copy()
    sky[2:7, 3:8] = True
    native = np.full(original.shape, level, np.float32)
    native[sky] = 42
    evidence = build_depth_evidence(native, sky, proxy, master.source_sha256)
    with np.errstate(all="raise"):
        baseline, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    assert aligned.valid_mask.any() and not aligned.valid_mask.all()
    assert not aligned.relative_depth.any()
    assert receipt["native_signal"]["p01"] == receipt["native_signal"]["p99"] == float(np.float32(level))
    assert baseline.pixels.tobytes() == master.pixels.tobytes()


def test_detail_weight_is_required_and_protected_pixels_stay_exact():
    master, evidence, proxy = step_scene()
    _, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    assert receipt["native_signal"]["weight"] == 1
    protected = np.zeros(master.shape, bool)
    protected[:10] = True
    result, _ = enhance_master_v5(master, aligned, protected_mask=protected)
    assert result.pixels[protected].tobytes() == master.pixels[protected].tobytes()
    assert np.any(result.pixels[~protected] != master.pixels[~protected])
    for signal in (None, {"weight": True}, {"weight": 1.01}):
        corrupted = replace(aligned, metadata={**aligned.metadata, "native_signal": signal})
        with pytest.raises(ValueError, match="native signal weight"):
            enhance_master_v5(master, corrupted)


def test_single_extreme_sample_cannot_flatten_a_supported_step():
    master, original, proxy = step_scene()
    native = original.native_depth.copy()
    native[4, 4] = 1e30
    evidence = build_depth_evidence(native, original.sky_mask, proxy, master.source_sha256)
    baseline, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    assert aligned.relative_depth[28, 80] - aligned.relative_depth[28, 32] > 0.1
    assert receipt["depth_response"]["depth_applied"] is True
    assert baseline.pixels[28, 32, 0] > master.pixels[28, 32, 0]


def test_calibrated_step_keeps_metric_values_and_invalid_holes():
    master, evidence, proxy = step_scene(calibrated=True, invalid=True)
    before = evidence.native_depth.tobytes()
    baseline, _, aligned, _ = _reconstruct(master, evidence, proxy)
    # Camera fixture has a one-meter factor and a fourfold enlargement.
    invalid = ~aligned.valid_mask
    assert invalid.sum() == 4 * 4 * 4
    assert not aligned.relative_depth[invalid].any()
    assert not aligned.metric_map_m[invalid].any()
    np.testing.assert_array_equal(baseline.pixels[invalid], master.pixels[invalid])
    np.testing.assert_allclose(aligned.metric_map_m[28, [16, 80]], [1, 2])
    assert aligned.relative_depth[28, 16] < aligned.relative_depth[28, 80]
    assert evidence.native_depth.tobytes() == before


@pytest.mark.parametrize("alpha", [False, True], ids=["unknown_sky", "nonopaque"])
def test_missing_surface_authority_prohibits_depth_and_exposure(alpha):
    opacity = np.ones((56, 112), np.float32)
    opacity[0, 0] = 0.5
    master, evidence, proxy = step_scene(alpha=opacity if alpha else None, sky_known=alpha, calibrated=True)
    baseline, receipt, aligned, _ = _reconstruct(master, evidence, proxy)
    assert not aligned.valid_mask.any()
    assert not aligned.relative_depth.any()
    assert not aligned.metric_map_m.any()
    assert baseline.pixels.tobytes() == master.pixels.tobytes()
    if alpha:
        assert receipt["alpha_abstention"] and receipt["depth_response"] is None
    else:
        assert receipt["depth_response"]["depth_applied"] is False
        assert receipt["native_signal"]["reason"] == "no_usable_surface"
        assert receipt["depth_response"]["strength"] == receipt["depth_response"]["max_exposure_stops"] == 0


def test_detail_finish_replays_identically_from_cold_and_cached_parents(request_case, tmp_path):
    cold = execute(request_case)
    warm = execute(replace(request_case, output_dir=tmp_path / "cached"))
    assert cold.depth_cache_misses == warm.depth_cache_hits == 1
    roots = []
    for parent, label in ((cold, "cold"), (warm, "warm")):
        request = LuxDepthV6Request(parent.output_root, tmp_path / label, depth_maps=DepthMapRecipe("guided_bilinear_v5"))
        result = run(prepare(request))
        verify_execution_evidence(result.output_root, source_root=parent.output_root, expected_plan_sha256=result.plan_sha256)
        roots.append(result.output_root / "input-0000")
    for filename in ("native-depth.npy", "relative-depth.npy", "depth-valid.npy", "baseline.npy", "delivery.tif"):
        assert (roots[0] / filename).read_bytes() == (roots[1] / filename).read_bytes()
