"""Exposure support must follow an eight-connected path through sparse returns."""

import numpy as np
import pytest
from scipy.ndimage import maximum_filter

from tests.lux_depth_v6.test_v8_residual_exposure import _MIN_GAIN, _disk_samples, _render
from transformation_portal.lux_depth_v5.stable_exposure import _sparse_step_field

pytestmark = pytest.mark.regression


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bridge", [0.0, 0.5, 1.0])
def test_endpoint_support_is_bounded_by_the_intervening_sample(bridge, reverse):
    field = np.zeros((9, 9))
    field[4, 4] = field[6, 5] = 1
    field[5, 4] = bridge
    if reverse:
        field = 1 - field
    original = field.copy()
    support = np.ones_like(field, bool)
    fitted = _sparse_step_field(field, support)
    assert fitted[4, 4] == fitted[6, 5] == field[5, 4]
    support[2, 2] = False
    assert _sparse_step_field(field, support)[4, 4] == field[4, 4]
    np.testing.assert_array_equal(field, original)


@pytest.fixture(scope="module", params=[518, 1008])
def disk(request):
    # Each site contributes two samples at the original area density.
    return _disk_samples(request.param, spacing=8, sample_count=request.param**2 // 1008)[:-1]


@pytest.mark.parametrize("level", [16, 20])
@pytest.mark.parametrize("offset", [(0, 1), (0, 2), (0, 3), (2, 2), (2, 1)])
def test_separated_pairs_preserve_remote_gain_at_fixed_density(disk, level, offset):
    raw, inside, reference, depth, contrast, spots = disk
    changed = spots | np.roll(spots, offset, axis=(0, 1))
    gain, aligned = _render(np.where(changed, level, raw))
    np.testing.assert_array_equal(aligned[~changed], depth[~changed])
    assert np.all(aligned[changed] > depth[changed])
    remote = ~maximum_filter(changed, size=7)
    assert np.percentile(np.abs(gain[remote] - reference[remote]), 99) <= 0.25
    assert np.median(gain[inside]) - np.median(gain[~inside]) >= 0.95 * contrast


@pytest.mark.parametrize("level", [16, 20])
@pytest.mark.parametrize("path", [[(0, 0), (1, 0), (2, 1)], [(0, 0), (-1, 1), (-2, 2)], [(0, 0), (0, 1), (1, 0)]])
def test_connected_line_endpoints_retain_depth_and_gain(disk, level, path):
    raw, inside, reference, depth, _, _ = disk
    changed = np.zeros_like(inside)
    for i, j in path:
        changed[len(raw) // 2 + i, len(raw) // 2 + j] = True
    scene = np.where(changed, level, raw)
    field = (scene - 10) / 10
    np.testing.assert_array_equal(_sparse_step_field(field, np.ones_like(inside)), field)
    gain, aligned = _render(scene)
    assert np.all(aligned[changed] > depth[changed])
    assert np.all(gain[changed] < np.median(gain[inside]))
    assert np.median(gain[inside]) - np.median(gain[~inside]) >= _MIN_GAIN
    remote = ~maximum_filter(changed, size=7)
    assert np.percentile(np.abs(gain[remote] - reference[remote]), 99) <= 0.25
