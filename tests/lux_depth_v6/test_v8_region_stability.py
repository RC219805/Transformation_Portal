"""Regression controls for mixed smooth and textured surfaces in retained V8 depth."""

import numpy as np
import pytest

from tests.lux_depth_v6.test_noise_aware_exposure import _scene
from tests.lux_depth_v6.test_v8_exposure import _gain, _paired_scene
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v5.regional_exposure import _regional_guide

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
