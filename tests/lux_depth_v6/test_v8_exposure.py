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
from transformation_portal.lux_depth_v5.stable_exposure import _transition_support, stable_response
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.reconstruction import reconstruct_depth_baseline

pytestmark = pytest.mark.regression

_V8 = DepthMapRecipe("guided_bilinear_v8")


def _gain(scene, recipe=_V8):
    before = scene[1].content_hash()
    image, receipt, aligned, _ = reconstruct_depth_baseline(*scene, recipe)
    assert before == scene[1].content_hash()
    return 100 * (image.pixels[..., 0] * 2 - 1), receipt["native_signal"], aligned


def _paired_scene(master, target, depth):
    proxy = create_proxy(master, target)
    h, w = proxy.transform.resized_shape
    y, x = np.ogrid[:h, :w]
    native = np.full(proxy.transform.padded_shape, 10, np.float32)
    native[:h, :w] = depth((x + 0.5) / w, (y + 0.5) / h)
    evidence = build_depth_evidence(native, np.zeros_like(native, bool), proxy, master.source_sha256)
    gain, _, aligned = _gain((master, evidence, proxy, _CONFIG))
    assert aligned.valid_mask.all()
    return gain, aligned.relative_depth


@pytest.mark.parametrize("ramps", [(0, 2), (2.399999, 2.400001), (3, 3.5, 4)])
def test_panel_retains_contrast_across_edge_phase_resolution_and_ramp_width(ramps):
    h, w = 1008, 2016
    master = ImageMaster(np.full((h, w, 3), 0.5, np.float32), "a" * 64, 32)
    center, corner = (h // 2, w // 2), (64, 64)
    gains = []
    for shift in (0, 1):
        for ramp in ramps:

            def panel(u, v, shift=shift, ramp=ramp):
                x, y = w * u - shift, h * v - shift
                distance = np.minimum(np.minimum(x - 607, 1409 - x), np.minimum(y - 303, 705 - y))
                return 10 - (np.clip(0.5 + distance / ramp, 0, 1) if ramp else distance > 0)

            for target in (518, 1008):
                gain, depth = _paired_scene(master, target, panel)
                assert depth[center] < depth[corner]
                assert gain[center] - gain[corner] >= 0.95 * 18.9207
                gains.append(gain[center])
    assert np.ptp(gains) <= 0.25


@pytest.mark.parametrize(
    "ramp,sigma,reference", [(4, 0.034, 17.99049377), (4, 0.04, 17.83630848), (2, 0.06, 5.9713), (3, 0.06, 5.9713)]
)
def test_short_panel_preserves_exposure_across_sampling_phase(ramp, sigma, reference):
    h, w = 1008, 2016
    master = ImageMaster(np.full((h, w, 3), 0.5, np.float32), "a" * 64, 32)
    texture = np.random.default_rng(42).standard_normal((32, 1008))
    y, x = np.ogrid[:h, :w]
    core = (np.abs(y - h / 2) <= h / 10) & (np.abs(x - w / 2) <= w / 10)
    gains, surfaces = [], []
    for shift in (0, 1):

        def panel(u, v, shift=shift):
            x, y = w * u - shift, h * v - shift
            inset = np.minimum(np.minimum(x - 607, 1409 - x), np.minimum(y - 303, 705 - y))
            depth = (10 - np.clip(0.5 + inset / ramp, 0, 1)).astype(np.float32)
            depth[:32] += sigma * texture
            return depth

        gain, depth = _paired_scene(master, 1008, panel)
        assert depth[h // 2, w // 2] < depth[h // 2, 64]
        assert gain[h // 2, w // 2] - gain[h // 2, 64] >= 0.95 * reference
        gains.append(gain)
        surfaces.append(depth)
    np.testing.assert_array_equal(surfaces[0][core], surfaces[1][core])
    delta = np.abs(gains[1] - gains[0])
    assert delta[core].max() <= 0.25
    assert np.percentile(delta[surfaces[0] == surfaces[1]], 99) <= 0.25
    if ramp == 4:
        assert np.percentile(delta, 99) <= 0.25


@pytest.mark.parametrize(
    "width,short_share", [(1, 0.8), (1.25, 0.8), (1.5, 0.8), (1.75, 0.8), (2, 0.8), (2.5, 0.4), (3.5, 0.0)]
)
def test_subpixel_ramp_preserves_physical_energy_and_respects_width(width, short_share):
    x = np.arange(112)
    texture = np.where(x < 16, 2 * (x % 2) - 1, 0)
    # A unit-height linear ramp integrates to 1 / width in squared slope.
    # Narrower rises can share the same samples as a two-interval ramp.
    # Use that conservative bound when setting the independent texture.
    amount = np.sqrt(0.25 / (max(2, width) * np.square(np.diff(texture)).sum()))
    for phase in np.arange(16) / 16:
        profile = np.clip(0.5 + (x - 56 - phase) / width, 0, 1) + amount * texture
        field = np.broadcast_to(profile, (28, 112))
        steps, short, _, _ = _transition_support(field, np.ones_like(field, bool), field.std())
        assert steps == pytest.approx(0.8)
        assert short == pytest.approx(short_share)


def test_narrow_oblique_transition_with_missing_samples_is_reflection_invariant():
    y, x = np.ogrid[:143, :117]
    field = np.clip(0.5 + x - 58 - 0.1 * (y - 71), 0, 1)
    support = (x != 59) | (y % 17 != 0)
    sd = field[support].std()
    original = _transition_support(field, support, sd)
    reflected = _transition_support(field[:, ::-1], support[:, ::-1], sd)
    assert original[0] > 0
    np.testing.assert_allclose(reflected, original, rtol=0, atol=1e-12)


def test_transition_support_tapers_smoothly_through_the_flank_limit():
    scores = []
    for fraction in np.linspace(0.1, 0.3, 41):
        # Both outside shoulders turn back, so the central step cannot
        # absorb them as part of a longer monotone transition.
        profile = np.repeat([fraction / 2, 0, 1, 1 - fraction / 2], [12, 2, 2, 12])
        field = np.broadcast_to(profile, (28, 28))
        score = _transition_support(field, np.ones_like(field, bool), field.std())[0]
        scores.append(score)
    assert scores[0] > 0.95 and scores[-1] < 0.05
    assert np.all((-0.1 < np.diff(scores)) & (np.diff(scores) <= 0))


@pytest.mark.parametrize("length", [2, 3, 4, 5])
def test_ramp_confidence_respects_independent_texture_energy(length):
    y, x = np.indices((196, 196))
    inset = np.minimum.reduce((x - 32, 163 - x, y - 32, 163 - y))
    panel = np.clip(inset / length, 0, 1)
    texture = np.where(y < 16, 2 * ((x + y) % 2) - 1, 0)

    def energy(field):
        return sum(np.square(np.diff(field, axis=axis)).sum() for axis in (0, 1))

    # The gradients are disjoint. Their squared sums set the exact share of
    # total variation carried by a fully supported panel on a textured wall.
    contrasts = []
    for share, expected in ((0.75, 0), (0.8125, 0.15625), (0.875, 0.5), (0.9375, 0.84375), (1, 1)):
        amount = np.sqrt(energy(panel) * (1 / share - 1) / energy(texture))
        gain, signal, aligned = _gain(_scene(10 - 2 * panel + 2 * amount * texture))
        assert aligned.valid_mask.all()
        assert aligned.relative_depth[96, 96] < aligned.relative_depth[180, 180]
        assert signal["step_energy"] == pytest.approx(share, abs=2e-5)
        assert signal["step_weight"] == pytest.approx(1 if length == 2 else expected, abs=2e-5)
        contrasts.append(gain[96, 96] - gain[180, 180])
    assert min(contrasts) > 8
    assert contrasts[-1] >= 0.95 * 18.9207
    if length > 2:
        assert contrasts[0] < contrasts[-1] * 0.6


@pytest.mark.parametrize("length", [3, 4, 5])
def test_transition_counts_each_difference_once_and_requires_both_complete_flanks(length):
    row = np.full(28, 20.0)
    row[:4] = 10
    row[4 : 5 + length] = np.linspace(10, 20, length + 1)
    field = np.broadcast_to(row, (28, 28))
    # At this scale each flank needs exactly four valid pairs.
    signal, offset = stable_response(_scene(field)[1])
    assert signal["step_energy"] == pytest.approx(1)
    assert offset is not None
    for missing in (0, -1):
        mask = np.zeros_like(field, bool)
        mask[:, missing] = True
        edge = field if missing == 0 else field[:, ::-1]
        signal, offset = stable_response(_scene(edge, sky=mask)[1])
        assert signal["step_energy"] == signal["edge_sd"] == 0
        assert signal["reason"] == "insufficient_step_support"
        assert offset is None


@pytest.mark.parametrize("bend", [0.00250, 0.00255, 0.00260])
def test_cross_grid_curvature_preserves_exposure_through_order_threshold(bend):
    master = ImageMaster(np.full((1008, 2016, 3), 0.5, np.float32), "a" * 64, 32)
    gains = []
    for target in (518, 1008):
        gain, _ = _paired_scene(master, target, lambda u, v: 10 + u + bend * (2 * v - 1) ** 2)
        assert np.ptp(np.log2(1 + gain / 100)) >= 0.2375
        gains.append(gain)
    assert np.percentile(np.abs(gains[0] - gains[1]), 99) <= 0.25


def test_endpoint_normalized_bends_retain_contrast_and_ambiguous_curvature_fades_gradually():
    y, x = np.indices((518, 518)) / 517
    for bend in (0.0050, 0.0055):
        gain, _, _ = _gain(_scene(10 + x + bend * (2 * y - 1) ** 2))
        assert np.ptp(np.log2(1 + gain / 100)) >= 0.2375
    # Move continuously beyond a quadratic surface into a broad residual.
    y, x = (np.indices((168, 168)) + 0.5) / 168
    weights = []
    for amplitude in np.linspace(0.015, 0.045, 16):
        signal, _ = stable_response(_scene(10 + x + amplitude * np.sin(2 * np.pi * y))[1])
        weights.append(signal["weight"])
    assert weights[0] == 1 and weights[-1] == 0
    assert np.all((-0.2 < np.diff(weights)) & (np.diff(weights) <= 0))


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


@pytest.mark.parametrize("middle", [11, 15, 19])
def test_split_step_needs_full_valid_flanks_beyond_both_differences(middle):
    depth = np.full((28, 28), 20, np.float32)
    depth[:5], depth[5] = 10, middle
    sky = np.zeros(depth.shape, bool)
    sky[0] = True
    gain, signal, _ = _gain(_scene(depth))
    assert signal["step_energy"] == pytest.approx(1)
    assert np.ptp(gain) > 18
    shifted = np.vstack((depth[1:], depth[-1:]))
    for scene in (_scene(depth, sky=sky), _scene(np.where(sky, np.nan, depth)), _scene(shifted)):
        gain, signal, _ = _gain(scene)
        assert signal["reason"] == "insufficient_step_support"
        assert not gain.any()


@pytest.mark.parametrize("size,turns", [(28, 0), (28, 1), (28, 2), (28, 3), (518, 0), (518, 1), (1008, 0), (1008, 1)])
def test_border_step_gain_survives_one_ulp_across_the_coherent_line_threshold(size, turns):
    # One more difference on the near side would lack its own outer
    # flank. Move just the last near sample toward the far surface.
    border = 2 * max(2, size // 64) + 1
    raw = np.full((size, size), 20, np.float32)
    raw[:border] = 10
    raised = np.nextafter(np.float32(10), np.float32(20))

    def render(count):
        raw[border - 1] = 10
        raw[border - 1, :count] = raised
        gain, signal, aligned = _gain(_scene(np.rot90(raw, turns)))
        assert aligned.valid_mask.all()
        assert signal["step_energy"] == pytest.approx(1)
        assert signal["unsupported_step_energy"] < 1e-10
        assert gain.max() > 18
        return gain, aligned.relative_depth

    clean, _ = render(0)
    one, _ = render(1)
    half, first = render(size // 2)
    extra, second = render(size // 2 + 1)
    whole, _ = render(size)
    assert np.count_nonzero(first != second) == 1
    for a, b in ((clean, one), (clean, whole), (half, extra), (clean, half)):
        assert np.abs(a - b).max() <= 0.01


@pytest.mark.parametrize("size,prefix", [(28, 4), (518, 90), (1008, 177)])
@pytest.mark.parametrize("turns", [0, 1])
def test_one_ulp_on_an_intermediate_plateau_cannot_join_two_rises(size, prefix, turns):
    # Only the second rise has a complete outer flank. Test a whole
    # scanline and a single sample at the former coherent-line cutoff.
    border = 2 * max(2, size // 64)
    depth = np.full((size, size), 20, np.float32)
    depth[: border - 1] = 10
    depth[border - 1 : border + 1] = 11

    def render(row, toward, count):
        raw = depth.copy()
        raw[row, :count] = np.nextafter(np.float32(11), np.float32(toward))
        gain, _, aligned = _gain(_scene(np.rot90(raw, turns)))
        assert aligned.valid_mask.all()
        return gain

    clean = render(border, 20, 0)
    assert clean.max() > 18
    for row, toward in ((border, 20), (border, 10), (border - 1, 10), (border - 1, 20)):
        whole = render(row, toward, size)
        before = render(row, toward, prefix)
        after = render(row, toward, prefix + 1)
        assert np.abs(clean - whole).max() <= 0.01
        assert np.abs(before - after).max() <= 0.01


def _border_ramp(master, target, start, width, *, transpose=False, reverse=False):
    def ramp(x, y):
        rise = np.clip(((x if transpose else y) - start) / width, 0, 1)
        return 11 - rise if reverse else 10 + rise

    gain, depth = _paired_scene(master, target, ramp)
    if transpose:
        gain, depth = gain.T, depth.T
    return gain[:15], depth[:15]


@pytest.mark.parametrize("width", [0.002, 0.003, 0.004])
@pytest.mark.parametrize("transpose", [False, True])
def test_continuous_border_ramp_preserves_response_at_both_resolutions(width, transpose):
    # Both grids sample a physical ramp with a full near plateau. Depending
    # on phase this is a single, split or compound rise on the native grid.
    master = ImageMaster(np.full((1008, 1008, 3), 0.5, np.float32), "a" * 64, 32)
    a, first = _border_ramp(master, 518, 0.032, width, transpose=transpose)
    b, second = _border_ramp(master, 1008, 0.032, width, transpose=transpose)
    np.testing.assert_array_equal(first, second)
    assert np.ptp(first) == 0
    assert np.max(np.abs(a - b)) <= 0.25
    assert min(a.min(), b.min()) > 18


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("start,shift,width", [(0.03218, 0.00004, 0.0028), (0.032, 1 / 1008, 0.003)])
def test_fractional_and_whole_row_translations_preserve_border_gain(target, reverse, start, shift, width):
    master = ImageMaster(np.full((1008, 1008, 3), 0.5, np.float32), "a" * 64, 32)
    a, first = _border_ramp(master, target, start, width, reverse=reverse)
    b, second = _border_ramp(master, target, start + shift, width, reverse=reverse)
    np.testing.assert_array_equal(first, second)
    assert np.max(np.abs(a - b)) <= 0.25
    assert min(np.abs(a).min(), np.abs(b).min()) > 15


@pytest.mark.parametrize("turns", range(4))
def test_in_frame_invalid_sample_cannot_supply_the_extra_flank(turns):
    # At 168 the minimum radius supplies four pairs and the physical
    # margin reaches five. The first row is only in that extra margin.
    profile = 10 + np.clip((np.arange(168) - 5) / 3, 0, 1)
    depth = np.broadcast_to(profile[:, None], (168, 168))
    sky = np.zeros_like(depth, bool)
    sky[0] = True
    depth, sky = np.rot90(depth, turns), np.rot90(sky, turns)
    clean, _, _ = _gain(_scene(depth))
    assert clean.max() > 18
    for scene in (_scene(depth, sky=sky), _scene(np.where(sky, np.nan, depth))):
        gain, signal, aligned = _gain(scene)
        assert not aligned.valid_mask[sky].any()
        assert signal["weight"] == 0 and not gain.any()


def test_fractional_flank_tapers_support_and_veto_only_for_excess_rise():
    # Four pairs provide full native support. The physical margin reaches
    # the fifth. A fractional endpoint can account for one interior slope.
    field = np.ones((168, 168), np.float64)
    valid = np.ones_like(field, bool)
    field[:5] = 0
    scores = []
    for excess in np.linspace(0.01, 0.02, 41):
        field[5], field[6] = 0.2 + excess, 0.4 + excess
        support, _, edge, rejected = _transition_support(field, valid, 1.0)
        scores.append((support, 1 - rejected, edge / (0.6 - excess)))
    np.testing.assert_allclose(scores[0], 1, atol=1e-12)
    np.testing.assert_allclose(scores[-1], 0, atol=1e-12)
    changes = np.diff(scores, axis=0)
    assert np.all((-0.05 < changes) & (changes < 0))


@pytest.mark.parametrize("cuts", [(0.0296, 0.031, 0.032), (0.031552, 0.032738, 0.034005)])
@pytest.mark.parametrize("transpose", [False, True])
def test_incomplete_border_ramp_has_consistent_interior_gain_across_grids(cuts, transpose):
    # Moving inward by one 518 row changes the first rise's eligibility
    # under a twice-truncated radius. Both grids sample each intermediate
    # depth once. Compare only the unchanged near interior.
    master = ImageMaster(np.full((1008, 1008, 3), 0.5, np.float32), "a" * 64, 32)

    def panel(x, y):
        t = x if transpose else y
        return np.array([10, 10.1, 10.116, 11])[np.searchsorted(cuts, t, side="right")]

    near = np.s_[:, :15] if transpose else np.s_[:15, :]
    first, depth = _paired_scene(master, 518, panel)
    second, other = _paired_scene(master, 1008, panel)
    np.testing.assert_array_equal(depth[near], other[near])
    assert np.abs(first[near] - second[near]).max() <= 0.25


@pytest.mark.parametrize("size", [518, 1008])
@pytest.mark.parametrize("turns", [0, 1])
def test_incomplete_border_ramp_tolerates_an_ulp_on_the_whole_bridge(size, turns):
    border = 2 * (size // 64)
    raw = np.full((size, size), 11, np.float32)
    raw[: border - 1] = 10
    raw[border - 1 : border + 1] = np.array([10.1, 10.1156], np.float32)[:, None]
    original, _, aligned = _gain(_scene(np.rot90(raw, turns)))
    assert aligned.valid_mask.all()
    for toward in (10, 11):
        raw[border] = np.nextafter(np.float32(10.1156), np.float32(toward))
        shifted, _, other = _gain(_scene(np.rot90(raw, turns)))
        assert other.valid_mask.all()
        assert np.count_nonzero(aligned.relative_depth != other.relative_depth) == size
        assert np.abs(original - shifted).max() <= 0.01


@pytest.mark.parametrize("turns", range(4))
def test_tiny_endpoint_cannot_veto_a_supported_two_increment_ramp(turns):
    # Four valid pairs suffice for a split step. The physical flank for
    # a compound ramp at this resolution rounds to five pairs instead.
    raw = np.full((168, 168), 11, np.float32)
    raw[:5], raw[5] = 10, 10.1
    clean, _, _ = _gain(_scene(np.rot90(raw, turns)))
    assert clean.max() > 18
    for row in (4, 6):
        shifted = raw.copy()
        shifted[row] = np.nextafter(raw[row], raw[5])
        gain, _, _ = _gain(_scene(np.rot90(shifted, turns)))
        assert np.abs(clean - gain).max() <= 0.01


def test_interior_rise_gradually_joins_a_ramp_for_both_support_and_veto():
    # Neither isolated rise dominates the other. A material bridge can
    # support their union only when both outer flanks are complete.
    field = np.ones((28, 28), np.float64)
    field[:5], field[5] = 0, 0.4
    valid = np.ones_like(field, bool)
    masked = valid.copy()
    masked[0] = False
    scores = []
    for fraction in np.linspace(0.01, 0.02, 41):
        field[6] = 0.4 + fraction
        supported, _, _, _ = _transition_support(field, valid, 1.0)
        _, _, edge, rejected = _transition_support(field, masked, 1.0)
        scores.append((supported, rejected, 1 - edge / (0.6 - fraction)))
    np.testing.assert_allclose(scores[0], 0, atol=1e-12)
    np.testing.assert_allclose(scores[-1], 1, atol=1e-12)
    changes = np.diff(scores, axis=0)
    assert np.all((0 < changes) & (changes < 0.04))


def test_incomplete_ramp_cannot_promote_the_remaining_half_line_to_full_strength():
    field = np.ones((56, 56), np.float64)
    field[:5] = 0
    for width in (27, 28, 29):
        # A genuine two-difference ramp lacks the first flank. The other
        # columns have complete steps. They can contribute at most their
        # own share of a full line, even at the original count threshold.
        field[4, :width] = 0.1
        supported, _, edge, rejected = _transition_support(field, np.ones_like(field, bool), 1.0)
        assert 0 < supported < 1 and rejected > 0
        assert 0.4 < edge <= (56 - width) / 56


def test_small_incomplete_ramp_fades_without_a_second_coherence_threshold():
    # The first difference falls outside the flank budget. Increase its
    # fraction through the quiet-flank interval on an otherwise uniform line.
    field = np.ones((28, 28), np.float64)
    field[:5] = 0
    edges = []
    for fraction in np.linspace(0.01, 0.02, 41):
        field[4] = fraction
        _, _, edge, _ = _transition_support(field, np.ones_like(field, bool), 1.0)
        edges.append(edge)
    assert edges[0] == pytest.approx(0.99)
    assert edges[-1] == 0
    assert np.all((-0.04 < np.diff(edges)) & (np.diff(edges) < 0))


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


@pytest.mark.parametrize("kind", ["localized", "broad", "predictive", "almost_ordered"])
def test_broad_and_localized_noise_must_not_drive_exposure(kind):
    h, w = 756, 1008
    if kind in ("predictive", "almost_ordered"):
        # Even reflected low-frequency error can predict all four quadrants.
        seed = 19 if kind == "predictive" else 81206
        field = np.random.default_rng(seed).standard_normal((h, w))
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
    if kind in ("predictive", "almost_ordered"):
        assert signal["improved_quadrants"] == 4
        assert signal["reason"] == "unconfirmed_spatial_trend"
    if kind == "almost_ordered":
        assert signal["ordered_fraction"] > 0.95


def test_split_transition_with_one_noisy_surface_retains_contrast():
    y, x = np.indices((168, 168))
    noise = np.random.default_rng(78912).standard_normal(y.shape)
    depth = np.where(x < 84, 10 + 0.1 * noise, 20)
    depth[:, 83] = 15
    gain, _, _ = _gain(_scene(depth))
    assert np.median(gain[:, :80]) - np.median(gain[:, 88:]) > 17


def test_nonplanar_scene_requires_separated_stable_surfaces_and_complete_windows():
    y, x = (np.indices((168, 168)) + 0.5) / 168
    broad = 2 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    panel = (x > 0.3) & (x < 0.7) & (y > 0.3) & (y < 0.7)
    field = broad + 1.2 * panel
    for unsupported in (broad, 0.05 * field):
        gain, _, _ = _gain(_scene(10 + unsupported))
        assert not gain.any()
    gain, signal, _ = _gain(_scene(10 + field))
    assert signal["weight"] == signal["region_weight"] == 0.5
    assert 0 < np.ptp(gain) < 10
    sky = np.zeros_like(panel)
    sky[::6, ::6] = True
    gain, signal, _ = _gain(_scene(10 + field, sky=sky))
    assert 0 < signal["weight"] < 0.5
    assert not gain[sky].any()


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


@pytest.mark.parametrize("kind", ["oblique", "partial", "curved"])
def test_noisy_gradients_remain_predictive_under_partial_validity(kind):
    y, x = (np.indices((168, 168)) + 0.5) / 168
    oblique = x + 0.4 * y
    slope = {
        "oblique": oblique,
        "partial": np.clip(oblique, 0.30, 0.95),
        "curved": (x - 0.52) ** 2 + 0.8 * (y - 0.31) ** 2,
    }[kind]
    noise = np.random.default_rng(7321).standard_normal(x.shape)
    sky = (x < 0.03) | ((x > 0.55) & (x < 0.63) & (y < 0.6))
    scene = _scene(10 + 0.1 * (_unit(slope) + noise), sky=sky)
    gain, _, _ = _gain(scene)
    reference, _, _ = _gain(scene, DepthMapRecipe("guided_bilinear_v5"))
    low, high = np.percentile(slope[~sky], (25, 75))

    def contrast(values):
        return np.median(values[(slope <= low) & ~sky]) - np.median(values[(slope >= high) & ~sky])

    assert contrast(gain) >= 0.95 * contrast(reference) > 0
    assert not gain[sky].any()
