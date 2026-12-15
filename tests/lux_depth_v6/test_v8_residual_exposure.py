"""V8 gain stability on nearly planar surfaces, distant texture and sparse returns."""

import numpy as np
import pytest
from scipy.fft import dctn, idctn
from scipy.ndimage import maximum_filter

from tests.lux_depth_v6.test_noise_aware_exposure import _scene
from tests.lux_depth_v6.test_v8_exposure import _gain, _paired_scene
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v5 import stable_exposure
from transformation_portal.lux_depth_v5.stable_exposure import _sparse_step_field

pytestmark = pytest.mark.regression
_MIN_GAIN = 0.95 * 100 * (2**0.25 - 1)


def _render(raw):
    gain, _, aligned = _gain(_scene(raw))
    assert aligned.valid_mask.all()
    return gain, aligned.relative_depth


def _one_increment(raw, point, value):
    before, first = _render(raw)
    assert np.nextafter(raw[point], value) == value != raw[point]
    raw[point] = value
    after, second = _render(raw)
    assert first[point] != second[point] and np.count_nonzero(first != second) == 1
    assert np.max(np.abs(after - before)) <= 0.01
    return before, after


def test_fallback_fades_before_unsupported_energy_reaches_half(monkeypatch):
    # Isolate the combination rule. The real disk now scores as a direct
    # step, so it no longer exercises the fallback at this boundary.
    raw = np.full((56, 56), 10.0, np.float32)
    raw[:, :28] = 9
    scene = _scene(raw)

    def transition(field, support, sd, *, signal):
        signal["short_boundary_density"] = 0.0
        return 0.2, 0.2, 0.0, rejected

    monkeypatch.setattr(stable_exposure, "_transition_support", transition)
    weights = []
    for rejected in (0.4, 0.45, 0.4999, 0.5, 0.5001):
        gain, signal, _ = _gain(scene)
        assert signal["step_weight"] == 0
        weights.append(signal["weight"])
        if rejected >= 0.4999:
            assert np.max(np.abs(gain)) <= 0.01
    assert weights[0] > weights[1] > weights[2] > weights[3] == weights[4] == 0
    assert weights[1] == pytest.approx(weights[0] / 2)


@pytest.mark.parametrize(
    "size,low,high,index,point",
    [
        (168, 1.9454956054687505e-05, 1.9455337524414067e-05, 16, (114, 123)),
        (168, 1.9454956054687505e-05, 1.9455337524414067e-05, 17, (115, 122)),
        (168, 1.9454956054687505e-05, 1.9455337524414067e-05, 18, (116, 121)),
        (518, 1.492919921875e-05, 1.4935302734375002e-05, 85, (384, 348)),
    ],
)
def test_disk_tilt_cannot_switch_exposure_on_one_increment(size, low, high, index, point):
    y, x = np.ogrid[:size, :size]
    u, v = (x + 0.5) / size - 0.5, (y + 0.5) / size - 0.5
    disk = u * u + v * v < 0.3**2
    raw, other = (np.where(disk, 9 + tilt * (u + v), 10).astype(np.float32) for tilt in (low, high))
    # Interleave adjacent quantizations at the original support threshold and either side.
    changed = np.flatnonzero(raw != other)
    assert np.unravel_index(changed[index], raw.shape) == point
    raw.flat[changed[:index]] = other.flat[changed[:index]]
    for gain in _one_increment(raw, point, other[point]):
        assert gain[size // 2, size // 2] > 0


def _half_height_panel(size):
    y, x = np.ogrid[:size, :size]
    start, right = size // 4, 3 * size // 8
    panel = (x < right) & (y >= start) & (y < start + size // 2)
    texture = (np.cos(np.pi * x / 3) * np.cos(np.pi * y / 3) - 1) / 8
    raw = np.where(panel, 9, 10 + np.where(x >= round(2 * size / 3), texture, 0)).astype(np.float32)
    return raw, panel, start, right


@pytest.mark.parametrize("size,transpose", [(168, False), (518, False), (518, True), (1008, False)])
def test_half_height_panel_keeps_gain_after_remote_wall_increment(size, transpose):
    raw, panel, _, right = _half_height_panel(size)
    point = (size // 8, right)
    if transpose:
        raw, panel, point = raw.T, panel.T, point[::-1]
    assert not panel[point]
    for gain in _one_increment(raw, point, np.nextafter(raw[point], np.float32(9))):
        assert gain[panel].min() > 0
        if size >= 518:
            assert gain[panel].min() >= _MIN_GAIN


@pytest.mark.parametrize("size,count", [(168, 43), (518, 134), (1008, 261)])
def test_adjacent_panel_increment_preserves_coherent_edge(size, count):
    raw, panel, start, right = _half_height_panel(size)
    value = np.nextafter(np.float32(9), np.float32(10))
    raw[start : start + count, right - 2] = value
    for gain in _one_increment(raw, (start + count, right - 2), value):
        if size >= 518:
            assert np.median(gain[panel]) >= _MIN_GAIN


@pytest.mark.parametrize("size", [518, 1008])
def test_shallow_panel_keeps_clean_contrast(size):
    raw, panel, _, _ = _half_height_panel(size)
    gain, _ = _render(raw)
    reference = np.median(gain[panel])
    slope = 2e-5 * ((np.arange(size) + 0.5) / size - 0.25)
    tilted, _ = _render(np.where(panel, 9 + slope, raw).astype(np.float32))
    assert reference >= _MIN_GAIN
    assert np.median(tilted[panel]) >= 0.95 * reference


@pytest.mark.parametrize("tilt,side", [(0.06, 0), (-0.06, 0), (0.06, 480), (-0.06, 480), (0.0, 560)])
def test_remote_texture_on_sloping_wall_preserves_cross_grid_panel_gain(tilt, side):
    h, w = 1008, 2016
    master = ImageMaster(np.full((h, w, 3), 0.5, np.float32), "a" * 64, 32)
    center = (h // 2, w // 2)
    core = np.s_[404:605, 808:1209]  # All 80,601 stationary samples.

    def surface(u, v, sigma):
        x, y = w * u, h * v
        inset = np.minimum(np.minimum(x - 607, 1409 - x), np.minimum(y - 303, 705 - y))
        wall = 10 + tilt * (u - 0.5)
        texture = 2 * sigma * np.sin(2 * np.pi * x / 16) * np.sin(2 * np.pi * y / 16)
        scene = wall - (wall - 9) * np.clip(0.5 + inset / 4, 0, 1)
        if side:
            recess = np.minimum(x - (w - side), y - 96)
            scene -= (scene - 9.5) * np.clip(0.5 + recess / 4, 0, 1)
        return scene + (y < 64) * texture

    def compare_grids(sigma):
        def sample(u, v):
            return surface(u, v, sigma)

        low, first = _paired_scene(master, 518, sample)
        high, second = _paired_scene(master, 1008, sample)
        np.testing.assert_array_equal(first[core], second[core])
        assert first[center] < first[h // 2, 64] and second[center] < second[h // 2, 64]
        assert abs(low[center] - high[center]) <= 0.25
        assert np.percentile(np.abs(low[core] - high[core]), 99) <= 0.25
        return np.array([gain[center] - gain[h // 2, 64] for gain in (low, high)])

    clean = compare_grids(0.0)
    assert np.all(clean > 0)
    if side:
        assert np.all(clean >= _MIN_GAIN)
    assert np.all(compare_grids(0.1) >= 0.95 * clean)


def test_intermediate_windows_require_valid_quiet_support_and_both_endpoints():
    field = np.repeat([0.0, 0.5, 1.0], [42, 84, 42])[None, :].repeat(168, axis=0)
    support = np.ones_like(field, bool)
    assert stable_exposure._plateau_response(field, support, 0.25)[0] == 1
    # A narrow invalid stripe in every middle window disqualifies that
    # surface even though the remaining samples all agree.
    support[:, 42:126:3] = False
    assert stable_exposure._plateau_response(field, support, 0.25)[0] == 0
    support.fill(True)
    field[:, 42:126:2] += 0.15
    assert stable_exposure._plateau_response(field, support, 0.25)[0] == 0
    field[:, 6:126] = 0.5
    assert stable_exposure._plateau_response(field, support, 0.25)[0] == 0


def _disk_samples(size, *, spacing, sample_count):
    y, x = np.ogrid[:size, :size]
    radius = np.hypot(y - (size - 1) / 2, x - (size - 1) / 2)
    disk = radius < 0.3 * size
    raw = np.where(disk, 10, 20).astype(np.float32)
    reference, depth = _render(raw)
    contrast = np.median(reference[disk]) - np.median(reference[~disk])
    assert contrast >= _MIN_GAIN
    # Preserve the seeded order and requested minimum distance between sites.
    rng = np.random.default_rng(42)
    candidates = rng.permutation(np.argwhere((radius > 0.07 * size) & (radius < 0.27 * size)))
    blocked = np.zeros_like(disk)
    spots = np.zeros_like(disk)
    edge = spacing - 1
    dy, dx = np.ogrid[-edge:spacing, -edge:spacing]
    exclude = dx**2 + dy**2 < spacing**2
    count = 0
    for i, j in candidates:
        if not blocked[i, j]:
            spots[i, j] = True
            blocked[i - edge : i + spacing, j - edge : j + spacing] |= exclude
            count += 1
            if count == sample_count:
                break
    assert count == sample_count
    return raw, disk, reference, depth, contrast, spots, rng


@pytest.fixture(scope="module", params=[168, 518, 1008])
def disk_scene(request):
    *scene, rng = _disk_samples(request.param, spacing=4, sample_count=request.param**2 // 504)
    return (*scene, rng.normal(size=scene[0].shape))


@pytest.mark.parametrize("surface", ["slope", "noise"])
def test_weak_disk_variation_retains_clean_contrast(disk_scene, surface):
    raw, disk, _, _, contrast, _, noise = disk_scene
    size = len(raw)
    variation = (np.arange(size) / size - 0.5) * 2 if surface == "slope" else noise
    gain, _ = _render(raw + np.where(disk, 0.001 * variation, 0))
    assert np.median(gain[disk]) - np.median(gain[~disk]) >= 0.95 * contrast


@pytest.mark.parametrize("seed", [3802697169, 1122124348])
def test_flat_wall_outside_a_smooth_error_patch_cannot_supply_jump_agreement(seed):
    height, width = 196, 280
    y, x = np.ogrid[:height, :width]
    frequencies = (np.pi * y / height) ** 2 + (np.pi * x / width) ** 2
    noise = np.random.default_rng(seed).standard_normal((height, width))
    smooth = idctn(dctn(noise, norm="ortho") * np.exp(-0.5 * (0.4 * height) ** 2 * frequencies), norm="ortho")
    patch = np.where(((x + 0.5) / width < 0.46) & ((y + 0.5) / height < 0.64), smooth, 0.0)
    gain, _ = _render(10 + 0.1 * (patch - patch.mean()) / patch.std())
    assert not gain.any()


@pytest.mark.parametrize("reverse", [False, True])
def test_sparse_step_fit_preserves_lines_gaps_and_incomplete_footprints(reverse):
    field = np.zeros((21, 21))
    field[4, 4:6] = field[10, 4:6] = 0.6
    field[4, 13:16] = 0.6
    field[10:13, 12:15] = 0.6 * np.eye(3)
    field[16, 4:7] = field[16, 8:11] = 0.6
    if reverse:
        field = 1 - field
    original = field.copy()
    support = np.ones_like(field, bool)
    support[8, 4] = False
    expected = field.copy()
    expected[4, 4:6] = field[4, 3]
    np.testing.assert_array_equal(_sparse_step_field(field, support), expected)
    np.testing.assert_array_equal(field, original)


@pytest.mark.parametrize("value,offset", [(16, None), (20, None), (20, (0, 1)), (20, (1, 1))])
def test_sparse_disk_returns_preserve_remote_gain_and_local_depth(disk_scene, value, offset):
    raw, disk, reference, depth, contrast, spots, _ = disk_scene
    changed = spots if offset is None else spots | np.roll(spots, offset, axis=(0, 1))
    gain, aligned = _render(np.where(changed, value, raw))
    np.testing.assert_array_equal(aligned[~changed], depth[~changed])
    assert np.all(aligned[changed] > depth[changed])
    remote = ~maximum_filter(changed, size=7)
    assert np.percentile(np.abs(gain[remote] - reference[remote]), 99) <= 0.25
    assert np.median(gain[disk]) - np.median(gain[~disk]) >= 0.95 * contrast
