"""Competing RGB boundaries must not cut holes through supported native surfaces."""

import numpy as np
import pytest

from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5 import photography

pytestmark = pytest.mark.unit


def _rail(*, paint, horizontal=False, rail_depth=5, start=504, width=2072):
    pixels = np.full((56, width, 3), 0.35, np.float32)
    pixels[:, width // 2 :] = 0.75
    pixels[:, start : start + 8] = 0.15
    if paint:
        pixels[:, start + 1] = 0.35
    if horizontal:
        pixels = pixels.transpose(1, 0, 2)
    master = ImageMaster(pixels, "a" * 64, 16)
    proxy = create_proxy(master, 518)
    x = (np.arange(518) + 0.5) * width / 518
    samples = np.where((start <= x) & (x < start + 8), rail_depth, np.where(x < width / 2, 10, 20))
    native = np.full(proxy.transform.padded_shape, 10, np.float32)
    native[:] = samples[:, None] if horizontal else samples
    height, width = master.shape
    calibration = {
        "width": width,
        "height": height,
        "fx": 300 * width / proxy.transform.resized_shape[1],
        "fy": 300 * height / proxy.transform.resized_shape[0],
        "cx": (width - 1) / 2,
        "cy": (height - 1) / 2,
        "coordinate_space": "canonical_master",
        "source": "synthetic unit calibration",
    }
    companion = {"path": "rail.tif", "source_sha256": master.source_sha256, "calibration": calibration}
    evidence = build_depth_evidence(native, np.zeros_like(native, bool), proxy, master.source_sha256, companion=companion)
    return evidence, master, proxy


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("depth", [5, 15])
def test_wall_colored_stripe_cannot_split_a_native_rail(horizontal, depth):
    scene = _rail(paint=True, horizontal=horizontal, rail_depth=depth)
    original = scene[0].content_hash()
    bilinear = photography.align_depth(*scene, refinement="bilinear")
    legacy = photography.align_depth(*scene, refinement="guided_bilinear_v6")
    guarded = photography.align_depth(*scene, refinement="guided_bilinear_v7")
    axis = 0 if horizontal else 1
    sign = np.sign(depth - 10)
    threshold = (depth + 10) / 2
    old = np.moveaxis(legacy.metric_map_m, axis, 1)
    new = np.moveaxis(guarded.metric_map_m, axis, 1)
    fallback = np.moveaxis(bilinear.metric_map_m, axis, 1)
    assert np.any((old[:, 505] - threshold) * sign < 0)  # Reproduce the legacy false opening.
    assert np.all((new[:, 504:512] - threshold) * sign > 0)
    np.testing.assert_array_equal(new[:, 502:506], fallback[:, 502:506])
    np.testing.assert_array_equal(new[:, 510:514], old[:, 510:514])
    for values in (new, np.moveaxis(guarded.relative_depth, axis, 1)):
        # Check every level, not just the halfway threshold.
        assert np.all(np.diff(values[:, 501:508], axis=1) * sign >= 0)
        assert np.all(np.diff(values[:, 508:515], axis=1) * sign <= 0)
    np.testing.assert_array_equal(guarded.valid_mask, bilinear.valid_mask)
    np.testing.assert_array_equal(guarded.support_confidence, bilinear.support_confidence)
    assert scene[0].content_hash() == original


@pytest.mark.parametrize("width,start", [(2072, 504), (2016, 503), (2016, 505)])
def test_single_clean_transition_can_still_move_within_a_native_interval(width, start):
    scene = _rail(paint=False, width=width, start=start)
    bilinear = photography.align_depth(*scene, refinement="bilinear")
    legacy = photography.align_depth(*scene, refinement="guided_bilinear_v6")
    guarded = photography.align_depth(*scene, refinement="guided_bilinear_v7")
    np.testing.assert_array_equal(guarded.metric_map_m, legacy.metric_map_m)
    np.testing.assert_array_equal(guarded.relative_depth, legacy.relative_depth)
    rail = np.s_[:, start : start + 8]
    assert np.mean((guarded.metric_map_m[rail] - 5) ** 2) < np.mean((bilinear.metric_map_m[rail] - 5) ** 2)


@pytest.mark.parametrize("horizontal", [False, True])
def test_conflicting_choices_do_not_cross_scratch_tile_seams(monkeypatch, horizontal):
    scene = _rail(paint=True, horizontal=horizontal)
    expected = photography.align_depth(*scene, refinement="guided_bilinear_v7")
    # A naive 101-pixel tile would separate the competing samples at 504/505.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 101**2)
    actual = photography.align_depth(*scene, refinement="guided_bilinear_v7")
    np.testing.assert_array_equal(actual.relative_depth, expected.relative_depth)
    np.testing.assert_array_equal(actual.metric_map_m, expected.metric_map_m)
    assert actual.metadata["ambiguous_pixels"] == expected.metadata["ambiguous_pixels"]
    assert actual.metadata["refined_pixels"] == expected.metadata["refined_pixels"]


def test_opposing_native_corner_directions_have_no_unique_transition():
    y, x = np.indices((28, 28))
    groups = (y >= 14) ^ (x >= 14)
    pixels = np.repeat(np.repeat(np.where(groups, 0.15, 0.35), 4, axis=0), 4, axis=1)
    master = ImageMaster(np.repeat(pixels[..., None], 3, axis=2).astype(np.float32), "a" * 64, 16)
    proxy = create_proxy(master, 28)
    evidence = build_depth_evidence((1 + groups).astype(np.float32), np.zeros_like(groups), proxy, master.source_sha256)
    bilinear = photography.align_depth(evidence, master, proxy, refinement="bilinear")
    legacy = photography.align_depth(evidence, master, proxy, refinement="guided_bilinear_v6")
    guarded = photography.align_depth(evidence, master, proxy, refinement="guided_bilinear_v7")
    corner = np.s_[54:58, 54:58]
    assert np.any(legacy.relative_depth[corner] != bilinear.relative_depth[corner])
    np.testing.assert_array_equal(guarded.relative_depth[corner], bilinear.relative_depth[corner])


@pytest.mark.parametrize("size,native", [(3913, 1008), (2072, 518), (4032, 518), (3584, 14), (3583, 14)])
def test_tile_ranges_cover_every_center_without_splitting_native_intervals(size, native):
    ranges = list(photography._guidance_ranges(size, 256, native))
    assert ranges[0][0] == 0 and ranges[-1][1] == size
    assert all(0 < stop - start <= 256 for start, stop in ranges)
    indices = np.floor((np.arange(size) + 0.5) * native / size - 0.5)
    for (_, stop), (start, _) in zip(ranges, ranges[1:]):
        assert start == stop
        assert indices[stop - 1] < indices[start]


def test_oversized_footprints_abstain_instead_of_processing_partial_transitions(monkeypatch):
    assert not list(photography._guidance_ranges(3585, 256, 14))
    scene = _rail(paint=False)
    baseline = photography.align_depth(*scene, refinement="bilinear")
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 3**2)
    actual = photography.align_depth(*scene, refinement="guided_bilinear_v7")
    assert actual.metadata["candidate_pixels"] == actual.metadata["refined_pixels"] == 0
    np.testing.assert_array_equal(actual.metric_map_m, baseline.metric_map_m)
