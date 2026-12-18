"""Regression controls for mixed smooth and textured surfaces in retained V8 depth."""

import math

import numpy as np
import pytest

from tests.lux_depth_v6.test_noise_aware_exposure import _scene
from tests.lux_depth_v6.test_v8_exposure import _gain, _paired_scene
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v5.regional_exposure import _regional_guide
from transformation_portal.lux_depth_v5.stable_exposure import (
    _confidence_field,
    _exposure_samples,
    _plateau_offsets,
    _plateau_response,
    _region_weight,
    _second_lag_weight,
)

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


@pytest.mark.parametrize("period,offset", [(14, 0), (16, 0), (16, 1), (32, 0), (64, 0)])
def test_distant_texture_on_fixed_master_does_not_rescale_panel_gain(period, offset):
    h, w = 1008, 2016
    master = ImageMaster(np.full((h, w, 3), 0.5, np.float32), "a" * 64, 32)
    y, x = np.ogrid[:h, :w]
    interior = (np.abs(y - h // 2) <= 100) & (np.abs(x - w // 2) <= 200)

    def surfaces(u, v):
        x, y = w * u - offset, h * v - offset
        inset = np.minimum(np.minimum(x - 607, 1409 - x), np.minimum(y - 303, 705 - y))
        texture = np.sin(2 * np.pi * w * u / period) * np.sin(2 * np.pi * h * v / period)
        return 10 - np.clip(0.5 + inset / 4, 0, 1) + np.where(h * v < 64, 0.2 * texture, 0)

    low, first = _paired_scene(master, 518, surfaces)
    high, second = _paired_scene(master, 1008, surfaces)
    np.testing.assert_array_equal(first[interior], second[interior])
    for gain in (low, high):
        assert gain[h // 2, w // 2] - gain[h // 2, 64] >= 0.95 * 18.9207
    assert np.max(np.abs(low[interior] - high[interior])) <= 0.25


@pytest.mark.parametrize(
    "size,sigma,width,radius,origin",
    [(518, 0.085, 2, 75, 0), (518, 0.085, 2, 88, 0.35), (1008, 0.06, 2, 171, 0.35), (1008, 0.06, np.sqrt(2), 171, 0)],
)
def test_shifted_oblique_panel_keeps_same_depth_gain(size, sigma, width, radius, origin):
    master = ImageMaster(np.full((size, 2 * size, 3), 0.5, np.float32), "a" * 64, 32)
    band = np.random.default_rng(42).standard_normal((round(size / 31.5), size))

    def panel(u, v, shift):
        x = size * u - 0.5 - size // 2 - (shift + origin) / 2
        y = size * v / 2 - 0.5 - size // 4
        inset = (radius - np.abs(x) - np.abs(y)) / np.sqrt(2)
        depth = (10 - np.clip(0.5 + 2 * inset / width, 0, 1)).astype(np.float32)
        depth[: len(band)] += sigma * band
        return depth

    left, first = _paired_scene(master, size, lambda u, v: panel(u, v, 0))
    right, second = _paired_scene(master, size, lambda u, v: panel(u, v, 1))
    center = (size // 2, size)
    assert first[center] == second[center]
    for gain in (left, right):
        assert gain[center] - gain[size // 2, 0] >= (10 if radius == 75 else 0.95 * 18.9207)
    delta = np.abs(left - right)
    assert delta[center] <= 0.25
    assert np.percentile(delta[first == second], 99) <= 0.25


@pytest.mark.parametrize("foreground,background", [(10, 20), (20, 10)])
def test_scattered_opposite_plane_samples_retain_local_detail_and_remote_gain(foreground, background):
    y, x = np.indices((168, 168))
    disk = np.hypot(y - 83.5, x - 83.5) < 0.3 * 168
    raw = np.where(disk, foreground, background).astype(np.float32)
    reference, _, _ = _gain(_scene(raw))
    # 56 separated points inside the disk. Keep their local assignments
    # even while limiting their collective influence on the exposure fit.
    changed = np.zeros_like(disk)
    changed[54:113:9, 55:81:7] = True
    changed[54:113:9, 91:118:7] = True
    raw[changed] = background
    gain, _, aligned = _gain(_scene(raw))
    assert aligned.valid_mask.all()
    assert np.all(aligned.relative_depth[changed] == aligned.relative_depth[0, 0])
    np.testing.assert_allclose(gain[changed], reference[0, 0], rtol=0, atol=0.01)
    np.testing.assert_allclose(gain[~changed], reference[~changed], rtol=0, atol=0.01)


def test_distant_texture_cannot_confirm_a_masked_step():
    n = 518
    y, x = np.indices((n, n))
    wall = np.where(x < n // 2, 10.0, 20.0)
    # Stagger holes on opposite flanks. There is no complete crossing.
    sky = ((x == n // 2 - 10) & (y < n - 10)) | ((x == n // 2 + 10) & (y > 8))
    stripes = np.where(y < 64, 2 * ((x // 19) % 2) * np.sign(15 - wall), 0)
    depth = np.where(y >= n - 12, 10 + 10 * ((x + y) % 2), wall + stripes)
    gain, signal, _ = _gain(_scene(depth, sky=sky))
    assert signal["plateau_weight"] == 0
    assert signal["weight"] == 0 and not gain.any()


def test_confidence_preserves_diagonal_support_incomplete_rings_and_borders():
    values = np.zeros((9, 9))
    values[0, 0] = values[3, 3] = values[4, 4] = values[7, 7] = 1
    support = np.ones_like(values, bool)
    support[6, 7] = False
    np.testing.assert_array_equal(_confidence_field(values, support), values)
    support[6, 7] = True
    result = _confidence_field(values, support)
    assert result[7, 7] == 0 and values[7, 7] == 1
    assert np.count_nonzero(values != result) == 1


def test_plateau_estimate_needs_quiet_interiors_and_retains_local_order():
    field = np.repeat([0.0, 0.8], 84)[None, :].repeat(168, axis=0)
    support = np.ones_like(field, bool)
    assert _plateau_response(field, support, 0.25)[0] == 1
    assert _plateau_response(field, support, 0.125)[0] == 0
    field[:, ::2] += 0.1
    assert _plateau_response(field, support, 0.25)[0] == 0
    delta = np.linspace(-1.0, 1.0, 1001)
    result = _plateau_offsets(delta, 1.0, 0.8)
    assert np.all(np.diff(result) > 0)
    np.testing.assert_allclose(result, -result[::-1], atol=1e-14)
    np.testing.assert_array_equal(result[[0, 500, 1000]], [-1, 0, 1])
