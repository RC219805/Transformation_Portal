"""V8 preserves native surface continuity without flattening oblique boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster, ImageProxy, ProxyTransform
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5 import photography
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe, reconstruct_depth

pytestmark = pytest.mark.unit


def _scene(rgb, target, native, sky=None):
    master = ImageMaster(rgb, "a" * 64, 32)
    proxy = create_proxy(master, target)
    h, w = master.shape
    calibration = {
        "width": w,
        "height": h,
        "fx": 300 * w / proxy.transform.resized_shape[1],
        "fy": 300 * h / proxy.transform.resized_shape[0],
        "cx": (w - 1) / 2,
        "cy": (h - 1) / 2,
        "coordinate_space": "canonical_master",
        "source": "synthetic unit calibration",
    }
    companion = {"path": "fixture.tif", "source_sha256": master.source_sha256, "calibration": calibration}
    sky = np.zeros_like(native, bool) if sky is None else sky
    evidence = build_depth_evidence(native, sky, proxy, master.source_sha256, companion=companion)
    return master, evidence, proxy


def _map(scene, recipe="guided_bilinear_v8"):
    return reconstruct_depth(*scene, DepthMapRecipe(recipe))[0]


def _rails(*, slope=0, width=4, start=504, paint=None, transposed=False, depth=5, repeated=False):
    h, w = 168, 2072

    def surfaces(y, x):
        u = x - slope * y - start
        mask = (u >= 0) & (u < width)
        if repeated:
            mask |= (u >= 12) & (u < 12 + width)
        return mask

    y, x = np.ogrid[:h, :w]
    truth = surfaces(y + 0.5, x + 0.5)
    rgb = np.full((h, w, 3), 0.4, np.float32)
    rgb[:, w // 2 :] = 0.6
    rgb[truth] = 0.8
    if paint:
        rgb[slice(*paint), : w // 2] = 0.4
    y, x = np.ogrid[: h // 4, : w // 4]
    mask = surfaces((y + 0.5) * 4, (x + 0.5) * 4)
    native = np.where(mask, depth, np.where(x < w // 8, 10, 20)).astype(np.float32)
    if transposed:
        rgb, native = rgb.transpose(1, 0, 2), native.T
    return _scene(rgb, 518, native), truth


@pytest.mark.parametrize("transposed", [True, False])
@pytest.mark.parametrize("paint", [(80, 81), (78, 82), (77, 81), (76, 84)])
@pytest.mark.parametrize("depth", [5, 15])
def test_transverse_stripe_cannot_erase_or_join_neighboring_rails(transposed, paint, depth):
    scene, truth = _rails(paint=paint, transposed=transposed, depth=depth, repeated=True)
    before = scene[1].content_hash()
    actual = _map(scene)
    baseline = _map(scene, "bilinear")
    assert actual.evidence_content_hash == scene[1].content_hash() == before
    np.testing.assert_array_equal(actual.valid_mask, baseline.valid_mask)
    np.testing.assert_array_equal(actual.support_confidence, baseline.support_confidence)
    for output in (actual.metric_map_m, actual.relative_depth):
        rows = output.T if transposed else output
        threshold = (rows[40, 495] + rows[40, 505]) / 2
        foreground = (rows[:, 495:528] - threshold) * np.sign(depth - 10) > 0
        np.testing.assert_array_equal(foreground, truth[:, 495:528])


@pytest.mark.parametrize(
    "slope,phase", [(0.125, 0), (0.25, 0), (0.5, 0), (1, 0), (2, 0), (1 / 3, 0), (-0.125, 0.5), (0.7, 1.5)]
)
def test_clean_oblique_contours_keep_the_supported_rgb_boundary(slope, phase):
    scene, truth = _rails(slope=slope, width=8, start=504 + phase)
    candidate = _map(scene)
    legacy = _map(scene, "guided_bilinear_v6")
    assert np.mean((candidate.metric_map_m[truth] - 5) ** 2) <= np.mean((legacy.metric_map_m[truth] - 5) ** 2)
    assert np.count_nonzero(candidate.metric_map_m[truth] > 7.5) <= np.count_nonzero(legacy.metric_map_m[truth] > 7.5)
    assert np.count_nonzero(candidate.metric_map_m[~truth] < 7.5) <= np.count_nonzero(legacy.metric_map_m[~truth] < 7.5)
    assert (candidate.metric_map_m < 7.5).any(axis=1).all()


def test_shared_anchor_across_tile_seam_matches_whole_interval(monkeypatch):
    scene, _ = _rails(paint=(78, 82))
    expected = _map(scene)
    # The rail's center is exactly a cut between two 4x master intervals.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 28**2)
    actual = _map(scene)
    np.testing.assert_array_equal(actual.metric_map_m, expected.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, expected.relative_depth)


@pytest.mark.parametrize("transposed", [True, False])
def test_smaller_master_skips_native_cells_and_has_no_out_of_frame_anchor(transposed):
    # The three master columns visit native intervals 1, 6, 11. Both
    # outermost pixels request a surface that would need an external anchor.
    master_values = np.tile(np.array([1, 0, 0], np.float32), (3, 1))
    native_values = np.tile((np.arange(14) + 3) // 5 % 2, (14, 1))
    if transposed:
        master_values, native_values = master_values.T, native_values.T
    master = ImageMaster(np.repeat(master_values[..., None], 3, axis=2), "d" * 64, 32)
    transform = ProxyTransform(master.shape, (14, 14), (14, 14))
    encoded = np.repeat(native_values[..., None], 3, axis=2).astype(np.uint8) * 255
    proxy = ImageProxy(encoded, transform, master.content_hash())
    raw = (native_values + 1).astype(np.float32)
    evidence = build_depth_evidence(raw, np.zeros_like(raw, bool), proxy, master.source_sha256)
    scene = master, evidence, proxy
    actual = _map(scene).relative_depth
    expected = _map(scene, "bilinear").relative_depth
    edges = np.s_[[0, -1], :] if transposed else np.s_[:, [0, -1]]
    np.testing.assert_allclose(actual[edges], expected[edges], atol=1e-7)
    assert np.all((actual[edges] > 0) & (actual[edges] < 1))


def test_painted_longitudinal_stripe_cannot_split_a_supported_rail():
    scene, truth = _rails(width=8)
    rgb = scene[0].pixels.copy()
    rgb[:, 505] = 0.4
    painted = _scene(rgb, 518, scene[1].native_depth)
    for sample in (scene, painted):
        actual = _map(sample)
        np.testing.assert_array_equal(actual.metric_map_m[:, 498:518] < 7.5, truth[:, 498:518])
        assert np.sqrt(np.mean((actual.metric_map_m[truth] - 5) ** 2)) <= 1.0


@pytest.mark.parametrize("x,extreme", [(4, 100.0), (23, 1.0)])
def test_cross_plane_impulse_cannot_pollute_an_otherwise_uniform_surface(x, extreme):
    rgb = np.full((56, 112, 3), 0.1, np.float32)
    rgb[:, 56:] = 0.8
    raw = np.full((14, 28), 10, np.float32)
    raw[:, 14:] = 20
    control = _map(_scene(rgb, 28, raw))
    raw[4, x] = extreme
    scene = _scene(rgb, 28, raw)
    old = _map(scene, "guided_bilinear_v7")
    assert np.any((old.metric_map_m < 10) | (old.metric_map_m > 20))
    restored = _map(scene)
    np.testing.assert_array_equal(restored.metric_map_m, control.metric_map_m)
    np.testing.assert_array_equal(restored.relative_depth, control.relative_depth)
    np.testing.assert_array_equal(restored.valid_mask, control.valid_mask)
    assert scene[1].native_depth.tobytes() == raw.tobytes()


@pytest.mark.parametrize("kind", ["color", "connected", "unknown_neighbor", "single_plane", "ordinary"])
def test_no_geometric_replacement_without_uniform_contradictory_evidence(kind):
    rgb = np.full((56, 112, 3), 0.1, np.float32)
    raw = np.full((14, 28), 10, np.float32)
    if kind != "single_plane":
        raw[:, 14:] = 20
    sky = np.zeros_like(raw, bool)
    raw[4, 4] = 15 if kind == "ordinary" else 100
    if kind == "color":
        rgb[16:20, 16:20] = 0.8
    if kind == "connected":
        raw[4, 5] = 100
    if kind == "unknown_neighbor":
        sky[3, 4] = True
    scene = _scene(rgb, 28, raw, sky)
    actual = _map(scene)
    legacy = _map(scene, "guided_bilinear_v7")
    np.testing.assert_array_equal(actual.metric_map_m, legacy.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, legacy.relative_depth)
    assert actual.metric_map_m[18, 18] > 10
