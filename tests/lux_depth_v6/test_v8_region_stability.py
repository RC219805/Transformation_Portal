"""Regression controls for mixed smooth and textured surfaces in retained V8 depth."""

import math

import numpy as np
import pytest

from tests.lux_depth_v6.test_noise_aware_exposure import _scene
from tests.lux_depth_v6.test_v8_exposure import _gain, _paired_scene
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v5.regional_exposure import _regional_guide
from transformation_portal.lux_depth_v5.stable_exposure import _exposure_samples, _region_weight, _second_lag_weight

pytestmark = pytest.mark.regression


def test_wider_noise_stencil_blends_only_with_complete_support():
    wave = np.cos(np.arange(51) * 2 * np.pi / 6)
    field = np.outer(wave, wave)
    support = np.ones_like(field, dtype=bool)
    ordinary, _ = _regional_guide(field.copy(), support)
    blended, _ = _regional_guide(field.copy(), support, second_lag_weight=0.5)
    center = (24, 24)
    assert ordinary[center] == field[center]
    assert blended[center] == pytest.approx((field[center] + field[22:27, 22:27].mean()) / 2)
    # Just outside the one-sample stencil, inside the two-sample stencil.
    support[24, 28] = False
    masked, _ = _regional_guide(field.copy(), support, second_lag_weight=1.0)
    assert masked[center] == field[center]


@pytest.mark.parametrize("regional", [0.0, 0.25, 0.5])
def test_wider_stencil_fades_as_direct_support_exceeds_the_regional_cap(regional):
    full = regional / 0.5
    assert _second_lag_weight(0.0, regional) == _second_lag_weight(0.5, regional) == full
    assert _second_lag_weight(0.75, regional) == 0.5 * full
    assert _second_lag_weight(np.nextafter(1.0, 0.0), regional) <= math.ulp(1.0)
    assert _second_lag_weight(1.0, regional) == 0.0


@pytest.mark.parametrize(
    "size,rows,low,high,index",
    [
        (168, 24, 3.212772309780121, 3.212772488594055, 1650),
        (518, 72, 1.8624681298825994, 1.8624721298825995, 24390),
        # Repeat at the saturation boundary after bounding narrow jumps.
        (168, 24, 2.9092902456826137, 2.9092903557929075, 678),
        (518, 72, 1.8106822530592406, 1.8106823168911346, 14731),
    ],
)
def test_one_float32_step_cannot_switch_periodic_wall_smoothing(size, rows, low, high, index):
    # Interleave two quantizations of the same six-sample texture. The
    # frozen split straddled the point where step confidence rounded to 1.
    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2
    disk = (x - center) ** 2 + (y - center) ** 2 < (0.3 * size) ** 2
    depth = np.where(disk, 10.0, 20.0)
    texture = np.where(y < rows, np.cos(x * np.pi / 3) * np.cos(y * np.pi / 3), 0.0)
    raw = (depth + low * texture).astype(np.float32)
    other = (depth + high * texture).astype(np.float32)
    changed = np.flatnonzero(raw != other)
    raw.flat[changed[:index]] = other.flat[changed[:index]]
    point = changed[index]
    before, _, first = _gain(_scene(raw))
    assert np.nextafter(raw.flat[point], other.flat[point]) == other.flat[point]
    raw.flat[point] = other.flat[point]
    after, _, second = _gain(_scene(raw))
    assert first.valid_mask.all() and second.valid_mask.all()
    assert np.count_nonzero(first.relative_depth != second.relative_depth) == 1
    for gain in (before, after):
        assert np.median(gain[disk]) > np.median(gain[~disk])
    assert np.max(np.abs(before - after)) <= 0.01


@pytest.mark.parametrize("size,reference_stops", [(518, 0.09619408), (1008, 0.09964829)])
@pytest.mark.parametrize("reverse", [False, True])
def test_quartile_tie_keeps_signed_plateau_contrast_across_one_float32_step(size, reference_stops, reverse):
    y, x = np.ogrid[:size, :size]
    radius = np.hypot(x - (size - 1) / 2, y - 0.6 * size)
    raw = np.where(radius < 0.29 * size, 15, 20).astype(np.float32)
    index = raw.size // 4 - 1
    noise = np.random.default_rng(15).standard_normal(raw.shape)
    raw.ravel()[:index] += 0.01 + 0.9 * np.abs(noise.ravel()[:index])
    # Reflect the entire scene about the wall to exercise the other quartile.
    if reverse:
        raw = 40 - raw
    direction = -1 if reverse else 1
    disk = radius <= 0.25 * size
    wall = (radius >= 0.33 * size) & (y >= 0.3 * size)
    gains = []
    for value in (20, np.nextafter(np.float32(20), np.float32(20 + direction))):
        raw.flat[index] = value
        gain, signal, aligned = _gain(_scene(raw))
        assert aligned.valid_mask.all()
        assert 0 < signal["region_weight"] <= 0.5
        stops = np.log2(1 + gain / 100)
        contrast = direction * (np.median(stops[disk]) - np.median(stops[wall]))
        assert contrast >= (0.08 if reverse else 0.9 * reference_stops)
        gains.append(gain)
    assert np.max(np.abs(gains[1] - gains[0])) <= 0.01


@pytest.mark.parametrize("area", [0.249, 0.25, 0.251])
def test_mixed_scene_has_consistent_exposure_on_both_grids(area):
    def surfaces(u, v):
        disk = (u - 0.5) ** 2 + (v - 0.5) ** 2 < area / np.pi
        texture = 1 + np.cos(2 * np.pi * 197 * u) * np.cos(2 * np.pi * 163 * v)
        scatter = np.cos(2 * np.pi * 41 * u) * np.cos(2 * np.pi * 57 * v) + np.sin(2 * np.pi * (62 * u + 13 * v))
        return np.where(disk, 10, 20) + (v < 0.125) * 2.5 * texture + 0.014 * scatter

    master = ImageMaster(np.full((1008, 1008, 3), 0.5, np.float32), "a" * 64, 32)
    gains = []
    for size in (518, 1008):
        gain, relative = _paired_scene(master, size, surfaces)
        assert relative[504, 504] < relative[-5, -5]
        assert gain[504, 504] > gain[-5, -5] + 4.0
        gains.append(gain)
    delta = np.abs(gains[1] - gains[0])
    assert delta[504, 504] <= 0.25
    assert np.percentile(delta, 99) <= 0.25


@pytest.mark.parametrize("size", [168, 518, 1008])
def test_slatted_surface_cannot_switch_exposure_after_one_wall_increment(size):
    y, x = np.ogrid[:size, :size]
    disk = (x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2 < (0.3 * size) ** 2
    raw = np.where(disk, 10 + (x // 2) % 2, 20).astype(np.float32)
    # Completing a supported path changes the normalization by a single
    # float32 increment. The slats span 10% of the original depth range.
    length = max(5, size // 64 + 1)
    increment = np.nextafter(np.float32(20), np.float32(21))
    raw[20, 10 : 10 + length - 1] = increment
    before, first, original = _gain(_scene(raw))
    raw[20, 10 + length - 1] = increment
    after, second, shifted = _gain(_scene(raw))
    assert original.valid_mask.all() and shifted.valid_mask.all()
    assert np.count_nonzero(original.relative_depth != shifted.relative_depth) == 1
    assert np.abs(after - before).max() <= 0.01
    for gain, signal in ((before, first), (after, second)):
        assert 0 < signal["region_weight"] <= 0.5
        assert np.median(gain[disk]) > np.median(gain[~disk])


def test_region_coverage_fades_with_slat_range_and_excludes_incomplete_windows():
    y, x = np.ogrid[:168, :168]
    disk = (x - 83.5) ** 2 + (y - 83.5) ** 2 < 50**2
    support = np.ones(disk.shape, dtype=bool)
    coverage = []
    for span in (0.08, 0.10, 0.12):
        field = np.where(disk, span * ((x // 2) % 2), 1.0)
        signal = dict(full_response_span=0.1, step_energy=1.0, noise_floor=0.005, jitter_margin=0.0)
        _region_weight(field, support, field[support], signal)
        coverage.append(signal["region_coverage"])
        # Every 5x5 window has a hole, including otherwise stable windows.
        masked = support.copy()
        masked[::4, ::4] = False
        assert _region_weight(field, masked, field[masked], signal) == 0
        assert signal["region_coverage"] == 0
    assert coverage[0] > 0
    assert coverage[1] == pytest.approx(coverage[0] / 2)
    assert coverage[2] == 0


@pytest.mark.parametrize("column,extreme,limit", [(4, 100, 40), (22, 1, 5)])
def test_isolated_cross_plane_impulse_preserves_remote_step_gain(column, extreme, limit):
    raw = np.full((14, 28), 10, np.float32)
    raw[:, 14:] = 20
    control, reference, _ = _gain(_scene(raw))
    assert reference["weight"] == 1.0
    assert control[7, 8] > control[7, 19]
    for value in (extreme, limit, np.nextafter(np.float32(limit), raw[4, column])):
        raw[4, column] = value
        gain, signal, aligned = _gain(_scene(raw))
        assert aligned.valid_mask.all()
        assert signal["weight"] == reference["weight"]
        np.testing.assert_allclose(gain[7, [8, 19]], control[7, [8, 19]], rtol=0, atol=0.001)


@pytest.mark.parametrize("wall,spike,adjacent,expected", [(10, 30, 10, 15), (10, 40, 12.5, 16.25), (20, 5, 17.5, 13.75)])
def test_tail_influence_fades_only_on_complete_isolated_support(wall, spike, adjacent, expected):
    raw = np.full((5, 5), wall, np.float32)
    support = np.ones_like(raw, bool)
    raw[2, 2], raw[1, 1] = spike, adjacent
    original = raw.copy()
    samples = _exposure_samples(raw, support, 10, 20)
    assert samples[12] == pytest.approx(expected)
    np.testing.assert_array_equal(raw, original)
    support[3, 3] = False
    assert _exposure_samples(raw, support, 10, 20)[12] == np.clip(spike, 10, 20)
    support[3, 3] = True
    raw[3, 3] = spike
    assert _exposure_samples(raw, support, 10, 20)[12] == np.clip(spike, 10, 20)
