"""Regression controls for exposure on retained native evidence in V8."""

import numpy as np
import pytest
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter

from tests.lux_depth_v6.test_noise_aware_exposure import _CONFIG, _scene
from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5.photography import enhance_master_v5
from transformation_portal.lux_depth_v5.stable_exposure import stable_response
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.reconstruction import reconstruct_depth_baseline

pytestmark = pytest.mark.regression

_V8 = DepthMapRecipe("guided_bilinear_v8")


def _gain(scene, recipe=_V8):
    before = scene[1].content_hash()
    image, receipt, aligned, _ = reconstruct_depth_baseline(*scene, recipe)
    assert before == scene[1].content_hash()
    return 100 * (image.pixels[..., 0] * 2 - 1), receipt["native_signal"], aligned


def test_one_native_sample_crossing_three_quarters_has_bounded_remote_influence():
    n = 1008
    split = 3 * n // 4
    remote = []
    for shift in (-1, 0, 1):
        depth = np.full((n, n), 20, np.float32)
        depth[:, :split] = 10
        depth[n // 2, split - 1 : split + 1] = [10] * (1 + shift) + [20] * (1 - shift)
        gain, signal, _ = _gain(_scene(depth))
        assert signal["center"] == pytest.approx(0.5 - 10 * shift / n**2, abs=1e-10)
        remote.append((gain[n // 3, n // 4], gain[n // 3, 15 * n // 16]))
    assert np.max(np.abs(np.diff(remote, axis=0))) <= 0.01
    assert remote[1][0] > 9 and remote[1][1] < -8


def test_same_photograph_at_two_native_grids_preserves_remote_brightness_and_step_contrast():
    master = ImageMaster(np.full((560, 2016, 3), 0.5, np.float32), "a" * 64, 32)
    remote = []
    for target in (518, 1008):
        proxy = create_proxy(master, target)
        h, w = proxy.transform.resized_shape
        native = np.full(proxy.transform.padded_shape, 20, np.float32)
        native[:h, : np.count_nonzero((np.arange(w) + 0.5) / w < 0.7498)] = 10
        evidence = build_depth_evidence(native, np.zeros_like(native, bool), proxy, master.source_sha256)
        gain, _, aligned = _gain((master, evidence, proxy, _CONFIG))
        assert aligned.valid_mask.all()
        near, far = gain[115, 503], gain[115, 1917]
        assert (100 + near) / (100 + far) == pytest.approx(2**0.25, abs=1e-6)
        remote.append((near, far))
    assert np.max(np.abs(np.diff(remote, axis=0))) <= 0.25


@pytest.mark.parametrize("orientation", ["horizontal", "vertical", "oblique"])
def test_cropped_masked_surface_occupancy_uses_fractional_endpoint_weights(orientation):
    y, x = np.indices((112, 168))
    sky = (y < 9) | (x < 16)
    coordinate = {"horizontal": y, "vertical": x, "oblique": x + 0.5 * y}[orientation]
    for fraction in (0.69, 0.70, 0.71, 0.75, 0.79, 0.80, 0.81):
        near = coordinate <= np.quantile(coordinate[~sky], fraction)
        gain, signal, _ = _gain(_scene(np.where(near, 10, 20), sky=sky))
        expected = np.clip((0.8 - near[~sky].mean()) * 10, 0, 1)
        assert signal["center"] == pytest.approx(expected, abs=1e-10)
        assert not gain[sky].any()
        assert np.ptp(gain[~sky]) > 15


@pytest.mark.parametrize("size", [28, 168, 518, 1008])
@pytest.mark.parametrize("inset", [0, 1])
def test_short_opposing_corner_bands_never_supply_complete_flanks(size, inset):
    radius, width = max(2, size // 64), int(size * 0.45)
    depth = np.full((size, size), 10, np.float32)
    depth[inset : inset + radius, :width] = 20
    depth[size - inset - radius : size - inset, -width:] = 20
    for field in (depth, depth.T):
        signal, offsets = stable_response(_scene(field)[1])
        # Only the short, inward-facing ends have complete flank support.
        assert signal["step_energy"] == pytest.approx(radius / (radius + (1 + inset) * width))
        assert signal["edge_sd"] == 0
        assert offsets is None and signal["weight"] == 0


@pytest.mark.parametrize("turns", range(4))
def test_exactly_supported_border_step_requires_every_valid_neighbor(turns):
    depth = np.full((28, 28), 20, np.float32)
    depth[:5] = 10  # Four pairs on either side of the step.
    mask = np.zeros(depth.shape, bool)
    mask[0] = True
    depth, mask = np.rot90(depth, turns), np.rot90(mask, turns)
    gain, signal, _ = _gain(_scene(depth))
    assert signal["step_energy"] == 1 and gain.max() > 18
    for scene in (_scene(depth, sky=mask), _scene(np.where(mask, np.nan, depth))):
        gain, signal, _ = _gain(scene)
        assert signal["reason"] == "insufficient_step_support"
        assert not gain.any()


@pytest.mark.parametrize("panels", [2, 3, 7, 14])
def test_repeated_panels_keep_full_contrast_and_exact_protected_samples(panels):
    y, x = np.indices((168, 168))
    depth = np.where((panels * x // 168) % 2, 20, 10)
    scene = _scene(depth)
    gain, _, aligned = _gain(scene)
    assert gain.max() == pytest.approx(18.9207, abs=0.001)
    assert gain.min() == 0
    protected = (y < 11) | (y == x)
    photo, _ = enhance_master_v5(scene[0], aligned, protected_mask=protected)
    assert photo.pixels[protected].tobytes() == scene[0].pixels[protected].tobytes()
    assert not aligned.exposure_offset.flags.writeable


@pytest.mark.parametrize("extreme", [1.0, 40.0])
@pytest.mark.parametrize("size", [168, 518])
def test_scattered_and_compact_tails_cannot_compress_remote_gain_but_a_thin_rail_has_support(extreme, size):
    y, x = np.indices((size, size))
    col = size // 8 if extreme < 10 else 7 * size // 8
    sky = (x < 8) | ((y < size // 8) & (x > size // 2))
    depth = np.where(x < size // 2, 10.0, 20.0)
    clean, _, _ = _gain(_scene(depth, sky=sky))
    assert clean.max() > 18
    dirty = depth.copy()
    dirty[np.arange(1, 5) * size // 5, col] = extreme
    dirty[size // 3 : size // 3 + 3, col : col + 3] = extreme
    gain, signal, _ = _gain(_scene(dirty, sky=sky))
    assert (signal["supported_minimum"], signal["supported_maximum"]) == (10, 20)
    np.testing.assert_array_equal(clean, gain)
    # The same tail level on a single-pixel connected diagonal can carry depth.
    rows = np.arange(13)
    depth[rows + size // 2, col + rows] = extreme
    gain, signal, _ = _gain(_scene(depth, sky=sky))
    boundary = "supported_minimum" if extreme < 10 else "supported_maximum"
    assert signal[boundary] == extreme
    rail, wall = gain[size // 2 + 6, col + 6], gain[size // 2 + 6, col - 2]
    assert rail > wall if extreme < 10 else rail < wall


@pytest.mark.parametrize("ulp", [False, True])
def test_exact_flat_and_single_ulp_abstain(ulp):
    depth = np.full((168, 168), 10, np.float32)
    if ulp:
        depth[:, 84:] = np.nextafter(np.float32(10), np.float32(20))
    gain, signal, _ = _gain(_scene(depth))
    assert signal["reason"] == "insufficient_native_spread"
    assert not gain.any()


def _unit(field):
    return (field - field.mean()) / field.std()


@pytest.mark.parametrize("kind", ["localized", "broad", "predictive"])
def test_broad_and_localized_noise_must_not_drive_exposure(kind):
    h, w = 756, 1008
    if kind == "predictive":
        # Even reflected low-frequency error can predict all four quadrants.
        field = np.random.default_rng(19).standard_normal((h, w))
        frequency = (np.pi * np.arange(h)[:, None] / h) ** 2 + (np.pi * np.arange(w)[None, :] / w) ** 2
        noise = idctn(dctn(field, norm="ortho") * np.exp(-0.5 * (h / 3) ** 2 * frequency), norm="ortho")
    else:
        field = np.random.default_rng(3098749599).standard_normal((h, w))
        noise = gaussian_filter(field, 0.07 * w)
    depth = 10 + 0.1 * _unit(noise)
    if kind == "localized":
        depth[:, w // 4 :] = 10
    gain, signal, _ = _gain(_scene(depth))
    assert not gain.any()
    if kind == "predictive":
        assert signal["improved_quadrants"] == 4
        assert signal["reason"] == "unconfirmed_spatial_trend"


@pytest.mark.parametrize("kind", ["one_sided", "correlated", "both_sides"])
def test_coherent_jump_keeps_contrast_with_noise_adjacent_to_the_boundary(kind):
    y, x = np.indices((168, 168))
    near = x < 84
    noise = np.random.default_rng(193).standard_normal(y.shape)
    if kind == "both_sides":
        depth = np.where(near, 9.9, 10.1) + 0.1 * noise
    else:
        if kind == "correlated":
            noise = _unit(gaussian_filter(noise, 0.07 * x.shape[1]))
        depth = np.where(near, 10 + 0.1 * noise, 20)
    scene = _scene(depth)
    gain, signal, _ = _gain(scene)
    reference, _, _ = _gain(scene, DepthMapRecipe("guided_bilinear_v5"))

    def contrast(values):
        return np.median(values[near]) - np.median(values[~near])

    assert signal["edge_sd"] >= 1
    assert contrast(gain) >= 0.95 * contrast(reference) > 0


@pytest.mark.parametrize("seed", [3713609816, 221825987])
def test_spatial_prediction_keeps_mixed_slopes_with_shorter_scale_residuals(seed):
    h, w = 756, 1008
    y, x = np.indices((h, w))
    slope = 0.8 * x / w + 0.2 * y / h
    noise = gaussian_filter(np.random.default_rng(seed).standard_normal((h, w)), w * 0.03475)
    scene = _scene(10 + 0.1 * (_unit(slope) + _unit(noise)))
    gain, signal, _ = _gain(scene)
    reference, _, _ = _gain(scene, DepthMapRecipe("guided_bilinear_v7"))

    def contrast(values):
        return np.median(values[slope < 0.25]) - np.median(values[slope > 0.75])

    assert signal["residual_fraction"] >= 0.25
    assert contrast(gain) >= 0.95 * contrast(reference) > 0


@pytest.mark.parametrize("kind", ["horizontal", "vertical", "oblique", "partial", "curved"])
def test_ordered_gradients_survive_under_a_validity_mask(kind):
    y, x = np.indices((168, 168)) / 168
    slope = {"horizontal": x, "vertical": y, "oblique": x + y, "partial": np.maximum(x, 0.5), "curved": x**2}[kind]
    sky = (x < 0.05) | (y < 0.05)
    gain, signal, _ = _gain(_scene(10 + 0.1 * _unit(slope), sky=sky))
    assert signal["ordered_fraction"] > 0.99
    assert not gain[sky].any()
    assert gain[20, 20] - gain[-20, -20] > 3
