"""The retained regional recipe requires spatial evidence for photographic edits."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tests.lux_depth_v6.test_noise_aware_exposure import _scene
from transformation_portal.lux_depth_v5.photography import enhance_master_v5
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.reconstruction import reconstruct_depth_baseline

pytestmark = pytest.mark.unit

_V5 = DepthMapRecipe("guided_bilinear_v5")
_V6 = DepthMapRecipe("guided_bilinear_v6")
_V7 = DepthMapRecipe("guided_bilinear_v7")
_N = 168


def _gain(scene, recipe):
    photo, receipt, aligned, _ = reconstruct_depth_baseline(*scene, recipe)
    return (photo.pixels[:, :, 0] * 2 - 1) * 100, receipt, aligned


@pytest.mark.parametrize("seed", [42, 3901])
@pytest.mark.parametrize("region", ["quarter", "center", "diagonal", "correlated"])
def test_local_random_variation_on_a_plane_is_not_geometry_for_exposure(region, seed):
    y, x = np.indices((_N, _N))
    area = {
        "quarter": x < _N // 4,
        "center": (abs(y - 84) < 42) & (abs(x - 84) < 42),
        "diagonal": abs(y - x) < 15,
        "correlated": y < _N // 4,
    }[region]
    noise = np.random.default_rng(seed).standard_normal(area.shape)
    if region == "correlated":
        noise = gaussian_filter(noise, 3)
    scene = _scene(10 + np.where(area, 0.1 * noise / noise.std(), 0))
    before = scene[1].content_hash()
    old, _, previous = _gain(scene, _V6)
    gain, receipt, aligned = _gain(scene, _V7)
    if region == "quarter":
        assert np.max(np.abs(old[area])) > 2
    assert receipt["schema"] == "tp.lux.depth_reconstruction.v5"
    assert receipt["native_signal"]["reason"] == "insufficient_coherent_structure"
    assert receipt["depth_response"]["changed_pixels"] == 0
    assert not gain.any()
    assert aligned.relative_depth.tobytes() == previous.relative_depth.tobytes()
    assert scene[1].content_hash() == before


@pytest.mark.parametrize("seed", [31, 271, 1287])
def test_smooth_noise_with_a_sharp_perimeter_does_not_establish_a_plateau(seed):
    y, x = np.indices((392, 518))
    disk = np.square(y - 173) + np.square(x - 265) < 83**2
    noise = gaussian_filter(np.random.default_rng(seed).standard_normal(x.shape), 10)
    scene = _scene(10 + np.where(disk, 0.1 * noise / noise.std(), 0))
    gain, receipt, aligned = _gain(scene, _V7)
    assert receipt["native_signal"]["reason"] == "insufficient_coherent_structure"
    assert not gain.any()
    assert np.ptp(aligned.relative_depth[disk]) > 0


@pytest.mark.parametrize("stride", [2, 3, 4])
def test_disconnected_lag_samples_never_authorize_edits(stride):
    values = np.zeros((_N, _N), np.float32)
    values[::stride, ::stride] = 10
    values[::stride, _N // 2 :: stride] = 20
    scene = _scene(values)
    assert _gain(scene, _V6)[0].max() > 18
    gain, receipt, aligned = _gain(scene, _V7)
    np.testing.assert_array_equal(aligned.valid_mask, values > 0)
    assert not gain.any()
    assert receipt["native_signal"]["reason"] == "insufficient_connected_support"


def test_equal_islands_are_not_combined_and_smaller_component_cannot_affect_exposure():
    y, x = np.indices((_N, _N))
    step = np.where(x < _N // 2, 10, 20)
    gap = (x >= _N // 2 - 2) & (x < _N // 2 + 2)
    assert not _gain(_scene(step, sky=gap), _V7)[0].any()
    gap = (y >= 120) & (y < 122)
    normal, _, _ = _gain(_scene(step, sky=gap), _V7)
    altered, _, _ = _gain(_scene(np.where(y >= 122, 1e28, step), sky=gap), _V7)
    assert normal[:120].max() > 18
    assert not normal[120:].any()
    np.testing.assert_array_equal(normal, altered)


@pytest.mark.parametrize("panels", [3, 7, 14])
@pytest.mark.parametrize("axis", ["horizontal", "vertical", "oblique"])
def test_repeated_supported_steps_keep_exposure(panels, axis):
    y, x = np.indices((_N, _N))
    coordinate = {"horizontal": y, "vertical": x, "oblique": (y + x) // 2}[axis]
    values = np.where((panels * coordinate // _N) % 2, 20, 10)
    scene = _scene(values)
    reference, _, _ = _gain(scene, _V5)
    gain, receipt, _ = _gain(scene, _V7)
    assert reference.max() > 18
    assert receipt["native_signal"]["step_energy"] > 0.95
    np.testing.assert_array_equal(gain, reference)


@pytest.mark.parametrize("extreme", [1e-25, 1e30])
def test_single_extreme_cannot_rescale_distant_photographic_gain(extreme):
    y, x = np.indices((_N, _N))
    values = np.where(x < _N // 2, 10.0, 20.0)
    clean, _, clean_map = _gain(_scene(values), _V7)
    values[40, 130 if extreme > 20 else 20] = extreme
    scene = _scene(values)
    gain, _, aligned = _gain(scene, _V7)
    # The original gain drops to 12.25% for a near extreme and 9.05% for a far one.
    assert _gain(scene, _V6)[0][20, 42] == pytest.approx(9.05077 if extreme > 20 else 12.2462, abs=1e-4)
    assert clean[20, 42] > 18
    np.testing.assert_array_equal(gain, clean)
    assert aligned.relative_depth.tobytes() != clean_map.relative_depth.tobytes()
    assert scene[1].native_depth[40, 130 if extreme > 20 else 20] == np.float32(extreme)


def test_local_noise_on_one_surface_is_smoothed_without_erasing_the_step():
    y, x = np.indices((_N, _N))
    region = x < _N // 4
    noise = np.random.default_rng(38).normal(0, 0.1, region.shape)
    scene = _scene(np.where(region, 10 + noise, np.where(x < _N // 2, 10, 20)))
    reference, _, old = _gain(scene, _V6)
    gain, receipt, aligned = _gain(scene, _V7)
    assert 0 < receipt["native_signal"]["smoothed_samples"] < _N**2 // 2
    assert gain[region].std() < 0.5 * reference[region].std()
    assert np.median(gain[region]) >= 0.95 * np.median(reference[region])
    np.testing.assert_array_equal(old.relative_depth, aligned.relative_depth)
    protected = y < 4
    result, _ = enhance_master_v5(scene[0], aligned, protected_mask=protected)
    assert result.pixels[protected].tobytes() == scene[0].pixels[protected].tobytes()
    assert not aligned.exposure_offset.flags.writeable
    assert replace(aligned, exposure_offset=np.zeros_like(gain)).content_hash() != aligned.content_hash()
    with pytest.raises(ValueError, match="offsets"):
        enhance_master_v5(scene[0], replace(aligned, exposure_offset=None))
    with pytest.raises(ValueError, match="bounded offsets"):
        replace(aligned, exposure_offset=np.full_like(gain, 1.1))


def test_low_amplitude_oblique_ramp_and_noisy_step_keep_measurable_contrast():
    y, x = np.indices((_N, _N))
    noise = np.random.default_rng(193).normal(0, 0.1, x.shape)
    for values in (10 + (x + y) * 0.0002, np.where(x < _N // 2, 9.9, 10.1) + noise):
        scene = _scene(values)
        reference, _, _ = _gain(scene, _V5)
        gain, _, _ = _gain(scene, _V7)

        def contrast(z):
            return np.median(z[:, :42]) - np.median(z[:, -42:])

        assert contrast(gain) >= 0.95 * contrast(reference) > 0
