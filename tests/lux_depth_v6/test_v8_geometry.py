"""V8 preserves native surface continuity without flattening oblique boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label

from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster, ImageProxy, ProxyTransform
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5 import photography, surface_continuity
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


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("cuts", [(3, 2, 3, 1), (5, 3, 4, 2, 2, 2)])
def test_turning_corner_remains_ordered_after_both_axis_vetoes(target, transpose, cuts, monkeypatch):
    # Displace only the RGB transition inside one right-angle depth footprint.
    # Rejecting a column used to create a new reversal on the fourth row.
    scale = len(cuts)
    start = 6 * scale + scale // 2
    stop = start + scale
    native = np.full((14, target), 5, np.float32)
    native[7:, 7:] = 10
    rgb = np.full((14 * scale, target * scale, 3), 0.1, np.float32)
    rgb[7 * scale :, 7 * scale :] = 0.8
    for row, cut in enumerate(cuts, start):
        rgb[row, start : start + cut] = 0.1
        rgb[row, start + cut : stop] = 0.8
    if transpose:
        rgb, native = rgb.transpose(1, 0, 2), native.T
    scene = _scene(rgb, target, native)
    before = scene[1].content_hash()
    actual = _map(scene)
    # Start a tile exactly at the turning footprint on both axes.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", (6 * scale + 2) ** 2)
    tiled = _map(scene)
    assert before == scene[1].content_hash() == actual.evidence_content_hash == tiled.evidence_content_hash
    assert actual.valid_mask.all() and tiled.valid_mask.all()
    for name, midpoint in (("relative_depth", 0.5), ("metric_map_m", 7.5)):
        values = getattr(actual, name)
        np.testing.assert_array_equal(values, getattr(tiled, name))
        corner = (values.T if transpose else values)[start:stop, start:stop]
        for axis in (0, 1):
            assert np.all(np.diff(corner, axis=axis) >= 0)
        assert np.count_nonzero(np.diff(corner[3] > midpoint)) == 1


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("scale,flip", [(3, 1), (4, -1)])
def test_transverse_corner_stays_ordered_across_neighboring_cells(target, transpose, scale, flip, monkeypatch):
    # A monotone RGB turn reaches the next native interval. At 3x the
    # guide cuts at 24, 24, 23 on rows 20..22. An anchor veto previously
    # introduced a second edge inside a horizontally flat footprint.
    native = np.full((14, target), 5, np.float32)
    native[7:, 7:] = 10
    turn = 7 * scale
    rgb = np.full((14 * scale, target * scale, 3), 0.1, np.float32)
    rgb[turn - 1 :, turn + scale :] = 0.8
    rgb[turn + 1 :, turn + scale - 1 :] = 0.8
    rgb[turn + 2 :, turn:] = 0.8
    rgb, native = rgb[::flip, ::flip], native[::flip, ::flip]
    if transpose:
        rgb, native = rgb.transpose(1, 0, 2), native.T
    scene = _scene(rgb, target, native)
    before = scene[1].content_hash()
    actual = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", (turn + 2) ** 2)
    tiled = _map(scene)
    assert before == scene[1].content_hash() == actual.evidence_content_hash == tiled.evidence_content_hash
    assert actual.valid_mask.all() and tiled.valid_mask.all()
    for name, midpoint in (("relative_depth", 0.5), ("metric_map_m", 7.5)):
        values = getattr(actual, name)
        np.testing.assert_array_equal(values, getattr(tiled, name))
        upright = (values.T if transpose else values)[::flip, ::flip]
        # Cover both adjoining cells and the next native interval on
        # either side, so moving the reversal to a seam cannot pass.
        window = slice(turn - 2 * scale, turn + 3 * scale)
        corner = upright[window, window]
        for axis in (0, 1):
            assert np.all(np.diff(corner, axis=axis) >= 0)
        assert np.count_nonzero(np.diff(upright[turn, window] > midpoint)) == 1


@pytest.mark.parametrize("partial", [False, True])
def test_transverse_order_allows_one_way_motion_but_not_a_return(partial):
    selected = np.array([[0, 0, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], float)
    bilinear = np.broadcast_to(np.array([0, 2 / 3, 1])[:, None], selected.shape)
    lower = np.zeros((4, *selected.shape), bool)
    lower[:2] = True
    accepted = np.ones_like(selected, bool)
    # Model a prior column veto. The middle row now goes 2/3 -> 0 -> 1.
    accepted[1, 0] = not partial
    rgb = np.repeat(selected[..., None], 3, axis=2)
    surface_continuity.guard_continuity(
        accepted,
        selected,
        bilinear,
        lower,
        np.full_like(selected, 0.5),
        np.zeros((3, 1), int),
        np.zeros((1, 4), int),
        rgb,
        (np.zeros_like(rgb), np.ones_like(rgb)),
    )
    assert accepted[[0, 2]].all()
    np.testing.assert_array_equal(accepted[1], not partial)


@pytest.mark.parametrize("opposed", [False, True])
def test_transverse_step_respects_unopposed_neighboring_turns(opposed):
    # The central footprint is flat along each native row. A rising turn
    # to its left contradicts the descending guide unless another turn
    # to its right supports a return (e.g. a narrow rail).
    index = np.repeat(np.arange(3), 3)
    proposed = np.array([[0, 0, 1, 1, 1, 0, 0, 0, 0]], float)
    near = np.ones_like(proposed, bool)
    bottom_left = (index == 0)[None, :]
    bottom_right = ((index == 2) & opposed)[None, :]
    rgb = np.repeat(proposed[..., None], 3, axis=2)
    veto = surface_continuity._scanlines(
        near,
        proposed,
        np.full_like(proposed, 0.5),
        (near, near, bottom_left, bottom_right),
        index,
        np.array([0]),
        rgb,
        (np.zeros_like(rgb), np.ones_like(rgb)),
        check_anchors=False,
    )
    np.testing.assert_array_equal(veto, ((index == 1) & (not opposed))[None, :])


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("stop", ["none", "gap", "polarity", "opposed", "oblique"])
def test_turn_order_stops_at_the_first_unsupported_interval(transpose, stop):
    lower = np.zeros((4, 6, 14), bool)
    lower[:, 2, 1] = True, True, True, False
    lower[:2, 2, 2:11] = True
    expected = np.zeros((6, 14), np.int8)
    expected[2, 2:11] = 1
    if stop == "opposed":
        lower[:, 2, 11] = True, True, False, True
        expected.fill(0)
    elif stop == "oblique":
        lower[:, 3, 1] = True, False, False, False
        expected.fill(0)
    elif stop == "gap":
        lower[:, 2, 6] = False
        expected[2, 6:] = 0
    elif stop == "polarity":
        lower[:, 2, 6:11] ^= True
        expected[2, 6:] = 0
    if transpose:
        lower = lower[[0, 2, 1, 3]].swapaxes(1, 2)
        expected = expected.T
    for budget in (14, 65536):
        np.testing.assert_array_equal(surface_continuity.native_run_order(lower, budget), expected)


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("row,col,edge_start", [(27, 28, 22), (28, 29, 24)])
def test_guided_turn_does_not_reverse_at_an_interpolated_neighbor(target, transpose, flip, row, col, edge_start, monkeypatch):
    # The row crosses native intervals [10,10] / [10,20] and then
    # [10,10] / [20,20]. Only the first has distinct guide colors.
    native = np.full((14, target), 10, np.float32)
    native[7:, 7:] = 20
    rgb = np.full((56, 4 * target, 3), 0.1, np.float32)
    rgb[row:, col:] = 0.8
    rgb[edge_start:, 30:] = 0.8
    if flip:
        native, rgb = native[:, ::-1], rgb[:, ::-1]
    if transpose:
        native, rgb = native.T, rgb.swapaxes(0, 1)
    scene = _scene(rgb, target, native)
    before = scene[1].content_hash()
    actual = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 46**2)
    tiled = _map(scene)
    assert before == scene[1].content_hash() == actual.evidence_content_hash == tiled.evidence_content_hash
    assert actual.valid_mask.all() and tiled.valid_mask.all()
    for field, midpoint in (("relative_depth", 0.5), ("metric_map_m", 15.0)):
        values = getattr(actual, field)
        np.testing.assert_array_equal(values, getattr(tiled, field))
        upright = values.T if transpose else values
        if flip:
            upright = upright[:, ::-1]
        # A whole-row fallback could move the reversal onto the other axis.
        corner = upright[26:34, 26:34]
        assert np.all(np.diff(corner, axis=0) >= 0)
        assert np.all(np.diff(corner, axis=1) >= 0)
        assert not (corner[1] > midpoint).any()
        assert np.count_nonzero(np.diff(corner[2] > midpoint)) == 1


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("after_veto", [False, True])
def test_guided_corner_checks_both_sides_after_local_fallback(target, transpose, flip, after_veto, monkeypatch):
    # Each channel rises monotonically. Different proxy colors can still
    # select 00110000, or 00111101 before the second cell falls back.
    native = np.full((14, target), 10, np.float32)
    native[7:, 7:] = 20
    if after_veto:
        rgb = np.full((56, target * 4, 3), 0.02, np.float32)
        rgb[:, 32:, :2] = (0.18, 0.2)
        rgb[27:, 28:, 0] = 0.25
        rgb[27:, 33:, 0] = 0.45
        rgb[28:, 32:, 0] = 0.45
        rgb[29:, 27:32, 0] = 0.25
    else:
        rgb = np.full((56, target * 4, 3), 0.01, np.float32)
        rgb[:, 30:] = 0.35
        rgb[27:, 28:] = 0.45
        rgb[28:, 28:] = 0.70
    if flip:
        native, rgb = native[:, ::-1], rgb[:, ::-1]
    if transpose:
        native, rgb = native.T, rgb.swapaxes(0, 1)
    scene = _scene(rgb, target, native)
    before = scene[1].content_hash()
    actual = _map(scene)
    # A seven-interval core ends at the shared center at column 30.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 46**2)
    tiled = _map(scene)
    assert scene[1].content_hash() == before == actual.evidence_content_hash == tiled.evidence_content_hash
    assert actual.valid_mask.all() and tiled.valid_mask.all()
    for name, midpoint in (("relative_depth", 0.5), ("metric_map_m", 15)):
        values = getattr(actual, name)
        np.testing.assert_array_equal(values, getattr(tiled, name))
        upright = values.T if transpose else values
        if flip:
            upright = upright[:, ::-1]
        corner = upright[26:34, 26:34]
        assert np.all(np.diff(corner, axis=0) >= 0)
        assert np.all(np.diff(corner, axis=1) >= 0)
        assert np.count_nonzero(np.diff(corner[1] > midpoint)) <= 1
        assert np.count_nonzero(np.diff(corner[2] > midpoint)) == 1


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("scale", [2, 3])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("length,adjust", [(2, False), (3, False), (3, True), (47, False)])
def test_wide_corner_cannot_return_between_transverse_intervals(target, scale, transpose, length, adjust, monkeypatch):
    native = np.full((14, target), 5, np.float32)
    native[7:, 7:] = 10
    g = 7 * scale
    rgb = np.full((14 * scale, target * scale, 3), 0.1, np.float32)
    # The RGB turn may be many native intervals beyond the geometric
    # turn. A single changed pixel must not create or erase a return.
    edge = g + length * scale
    rgb[g - scale :, edge:] = 0.8
    rgb[g + 1 :, edge - scale :] = 0.8
    rgb[g + 2 * scale :, g:] = 0.8
    if adjust:
        rgb[g, edge - 1] = 0.8
    if transpose:
        rgb, native = rgb.swapaxes(0, 1), native.T
    scene = _scene(rgb, target, native)
    before = scene[1].content_hash()
    result = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", (g + 2) ** 2)
    tiled = _map(scene)
    assert before == scene[1].content_hash() == result.evidence_content_hash == tiled.evidence_content_hash
    assert result.valid_mask.all() and tiled.valid_mask.all()
    for field, midpoint in (("relative_depth", 0.5), ("metric_map_m", 7.5)):
        data = getattr(result, field)
        np.testing.assert_array_equal(data, getattr(tiled, field))
        profile = (data.T if transpose else data)[g, g - 2 * scale : edge + scale]
        assert np.all(np.diff(profile) >= -1e-5)
        assert np.count_nonzero(np.diff(profile > midpoint)) == 1


def test_unresolved_corner_falls_back_only_in_its_own_footprint(monkeypatch):
    # Exercise exhaustion using one veto round. The second footprint has a
    # supported straight edge whose selected depths must survive unchanged.
    monkeypatch.setattr(surface_continuity, "_MAX_CONTINUITY_ROUNDS", 1)
    y = (np.arange(5)[:, None] + 0.5) / 5
    x = (np.arange(9)[None, :] + 0.5) / 9
    corner = x >= np.array([0.8, 0.5, 0.7, 0.3, 0.3])[:, None]
    selected = np.column_stack((corner, np.broadcast_to(y >= 0.5, corner.shape))).astype(float)
    bilinear = np.column_stack((x * y, np.broadcast_to(y, corner.shape)))
    lower = np.zeros((4, *selected.shape), bool)
    lower[:3, :, :9] = True
    lower[:2, :, 9:] = True
    accepted = np.ones_like(selected, bool)
    rgb = np.repeat(selected[..., None], 3, axis=2)
    surface_continuity.guard_continuity(
        accepted,
        selected,
        bilinear,
        lower,
        np.full_like(selected, 0.5),
        np.zeros_like(y, int),
        np.repeat([[0, 1]], 9, axis=1),
        rgb,
        (np.zeros_like(rgb), np.ones_like(rgb)),
    )
    assert not accepted[:, :9].any()
    assert accepted[:, 9:].all()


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


def test_clean_one_in_eight_rail_beats_a_global_bilinear_fallback():
    scene, truth = _rails(slope=0.125, width=8)
    assert truth.sum() == 1344
    guided = _map(scene).metric_map_m[truth]
    bilinear = _map(scene, "bilinear").metric_map_m[truth]
    assert np.sqrt(np.mean((guided - 5) ** 2)) <= 0.3125 < np.sqrt(np.mean((bilinear - 5) ** 2))
    assert np.count_nonzero(guided > 7.5) <= 6 < np.count_nonzero(bilinear > 7.5)


@pytest.mark.parametrize(
    "target,phase,two_tone,transpose,reverse,adjacent",
    [
        (518, 502.75, False, False, False, False),
        (1008, 502.75, False, False, False, False),
        (518, 503.75, True, True, False, False),
        (518, 502.25, True, False, True, True),
        (518, 502.75, False, True, True, True),
    ],
)
def test_oblique_native_path_survives_a_transverse_stripe_and_retiling(
    target, phase, two_tone, transpose, reverse, adjacent, monkeypatch
):
    w, h = target * 4, 168
    y, x = np.ogrid[:h, :w]
    offset = x - y - phase
    starts = (0, 20) if adjacent else (0,)
    rails = [(offset >= start) & (offset < start + 8) for start in starts]
    rgb = np.full((h, w, 3), 0.1, np.float32)
    if two_tone:
        rgb[offset >= 4] = 0.8
    rgb[np.logical_or.reduce(rails) & ((y < 78) | (y >= 82))] = 0.4 if two_tone else 0.8
    ny, nx = np.ogrid[: h // 4, :target]
    delta = (nx - ny) * 4 - phase
    support = np.logical_or.reduce([(delta >= start) & (delta < start + 8) for start in starts])
    assert label(support)[1] == len(rails)
    raw = np.where(support, 5, np.where(nx < 3 * target // 4, 10, 20)).astype(np.float32)
    if reverse:
        raw = 25 - raw
    if transpose:
        rgb, raw = rgb.transpose(1, 0, 2), raw.T
    scene = _scene(rgb, target, raw)
    original = scene[1].content_hash()
    actual = _map(scene)
    # Cut the tile at native center 19, the start of the painted band.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 78**2)
    tiled = _map(scene)
    assert original == scene[1].content_hash() == actual.evidence_content_hash
    assert actual.valid_mask.all()
    # The rail occupies <1% of the native grid. The fixed relative
    # endpoints are 0 and 0.25, reflected about 0.5 for a far rail.
    for name, midpoint in (("metric_map_m", 17.5 if reverse else 7.5), ("relative_depth", 0.875 if reverse else 0.125)):
        z = getattr(actual, name)
        np.testing.assert_array_equal(getattr(tiled, name), z)
        z = z.T if transpose else z
        assert np.isfinite(z).all()
        foreground = z > midpoint if reverse else z < midpoint
        assert label(foreground)[1] == len(rails)
        for rail in rails:
            assert (foreground & rail).any(axis=1).all()
            paths, _ = label(foreground & rail)
            center = rail.argmax(axis=1) + 4
            assert paths[56, center[56]] == paths[104, center[104]] != 0


@pytest.mark.parametrize("excluded", [False, True])
def test_oblique_path_stops_at_a_native_gap_even_when_rgb_is_continuous(excluded):
    (master, evidence, _), _truth = _rails(slope=1, width=8, start=502.75)
    native = evidence.native_depth.copy()
    sky = np.zeros_like(native, bool)
    if excluded:
        sky[19:21] = True
    else:
        native[19:21, :259] = 10
    scene = _scene(master.pixels, 518, native, sky)
    actual = _map(scene)
    baseline = _map(scene, "bilinear")
    np.testing.assert_array_equal(actual.valid_mask, baseline.valid_mask)
    np.testing.assert_array_equal(actual.valid_mask[78:82], not excluded)
    for values, midpoint in ((actual.metric_map_m, 7.5), (actual.relative_depth, 0.125)):
        rail = actual.valid_mask & np.isfinite(values) & (values < midpoint)
        assert label(rail)[1] == 2
        assert not rail[78:82].any()


@pytest.mark.parametrize("target", [518, 1008])
@pytest.mark.parametrize("transpose", [False, True])
def test_opposite_guide_displacements_keep_an_edge_connected_rail(target, transpose, monkeypatch):
    # The guide shifts left then right by half a rail. Each scanline can
    # keep two rail pixels while the two halves touch only at a corner.
    rgb = np.full((112, target * 4, 3), 0.1, np.float32)
    rgb[:52, 504:508] = rgb[60:, 504:508] = 0.8
    rgb[52:56, 502:506] = rgb[56:60, 506:510] = 0.8
    raw = np.full((28, target), 10, np.float32)
    raw[:, 3 * target // 4 :] = 20
    raw[:, 126] = 5
    if transpose:
        rgb, raw = rgb.transpose(1, 0, 2), raw.T
    scene = _scene(rgb, target, raw)
    before = scene[1].content_hash()
    expected = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 74**2)
    tiled = _map(scene)
    assert before == scene[1].content_hash() == tiled.evidence_content_hash
    assert tiled.valid_mask.all()
    for name in ("metric_map_m", "relative_depth"):
        values = getattr(tiled, name)
        np.testing.assert_array_equal(values, getattr(expected, name))
        rows = values.T if transpose else values
        rail = rows < (rows[20, 495] + rows[20, 506]) / 2
        assert label(rail)[1] == 1
        path, count = label(rail[:, 504:508])
        assert count == 1 and path[32, 1] == path[80, 1] != 0


@pytest.mark.parametrize("target", [518, 1008])
def test_shifted_oblique_rail_bounds_detached_pixels_after_retiling(target, monkeypatch):
    # The RGB guide moves four pixels left and then right. The native
    # rail stays fixed at 448 <= x - y < 456 in master pixel coordinates.
    y, x = np.ogrid[:112, : target * 4]
    u = x - y - 448
    truth = (u >= 0) & (u < 8)
    shift = np.zeros((112, 1), dtype=np.int32)
    shift[54:58] = -4
    shift[58:62] = 4
    rgb = np.full((112, target * 4, 3), 0.1, np.float32)
    rgb[(u >= shift) & (u < shift + 8)] = 0.8
    ny, nx = np.ogrid[:28, :target]
    native = ((nx - ny) >= 112) & ((nx - ny) < 114)
    assert label(native)[1] == 1
    raw = np.where(native, 5, np.where(nx >= 3 * target // 4, 20, 10)).astype(np.float32)
    scene = _scene(rgb, target, raw)
    before = scene[1].content_hash()
    expected = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 60**2)
    tiled = _map(scene)
    assert scene[1].content_hash() == before
    assert expected.valid_mask.all() and tiled.valid_mask.all()
    for name, cutoff, limit in (("metric_map_m", 7.5, 1), ("relative_depth", 0.125, 0)):
        values = getattr(expected, name)
        assert values.tobytes() == getattr(tiled, name).tobytes()
        foreground = values < cutoff
        path, _ = label(foreground & truth)
        assert path[0, 452] == path[-1, 452 + 111] != 0
        # The inherited metric island at (58, 513) may disappear. Bound
        # all detached pixels independently of the four-connected path.
        components, _ = label(foreground)
        assert np.count_nonzero(foreground & (components != components[0, 452])) <= limit


def test_shared_anchor_across_tile_seam_matches_whole_interval(monkeypatch):
    scene, _ = _rails(paint=(78, 82))
    expected = _map(scene)
    # The rail's center is exactly a cut between two 4x master intervals.
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 28**2)
    actual = _map(scene)
    np.testing.assert_array_equal(actual.metric_map_m, expected.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, expected.relative_depth)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize(
    "w,h,target,start,split,end,paint,limit",
    [
        (2072, 168, 518, 504, 506, 508, (78, 82), 0),
        (2016, 164, 518, 490, 492, 494, (76, 80), 0),
        (4032, 327, 518, 981, 985, 989, (199, 206), 0),
        (4032, 336, 1008, 981, 985, 989, (199, 206), 7),
    ],
)
def test_opposite_background_tones_cannot_erase_both_sides_of_a_rail(transpose, w, h, target, start, split, end, paint, limit):
    # Same column sampling as the full 4032x2688 pair, with a shorter
    # master so this regression remains inexpensive in the core lane.
    rgb = np.full((h, w, 3), 0.1, np.float32)
    rgb[:, split:] = 0.8
    rgb[: paint[0], start:end] = 0.4
    rgb[paint[1] :, start:end] = 0.4
    x = (np.arange(target) + 0.5) * w / target
    depth = np.where((start <= x) & (x < end), 5, np.where(x < w / 2, 10, 20))
    raw = np.broadcast_to(depth, (round(h * target / w), target)).astype(np.float32)
    if transpose:
        rgb, raw = rgb.transpose(1, 0, 2), raw.T
    scene = _scene(rgb, target, raw)
    before = scene[1].content_hash()
    actual = _map(scene)
    assert scene[1].content_hash() == actual.evidence_content_hash == before
    assert actual.valid_mask.all()
    metric = actual.metric_map_m.T if transpose else actual.metric_map_m
    relative = actual.relative_depth.T if transpose else actual.relative_depth
    cutoff = (relative[40, split] + relative[40, start - 10]) / 2
    assert (relative[:, start:end] < cutoff).any(axis=1).all()
    assert (metric[:, start:end] < 7.5).any(axis=1).all()
    assert np.count_nonzero(metric[slice(*paint), start:end] > 7.5) <= limit


@pytest.mark.parametrize("transpose", [False, True])
def test_two_tone_seam_and_real_opening_survive_retiling(transpose, monkeypatch):
    rgb = np.full((168, 2072, 3), 0.1, np.float32)
    rgb[:, 506:] = 0.8
    rgb[:78, 504:508] = rgb[82:, 504:508] = 0.4
    raw = np.full((42, 518), 10, np.float32)
    raw[:, 259:] = 20
    raw[:, 126] = 5
    # The lower gap has native wall support despite a continuous RGB rail.
    raw[27:33, 126] = 10
    if transpose:
        rgb, raw = rgb.transpose(1, 0, 2), raw.T
    scene = _scene(rgb, 518, raw)
    # Force the two opposing assignments inside one tile, then exactly
    # across a cut at native index 126 (seven 18-interval tiles).
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 130**2)
    reference = _map(scene)
    monkeypatch.setattr(photography, "_MAX_CHUNK_PIXELS", 74**2)
    tiled = _map(scene)
    for key in ("candidate_pixels", "refined_pixels", "ambiguous_pixels"):
        assert tiled.metadata[key] == reference.metadata[key]
    for name in ("metric_map_m", "relative_depth"):
        values = getattr(tiled, name)
        np.testing.assert_array_equal(values, getattr(reference, name))
        rows = values.T if transpose else values
        cutoff = (rows[40, 495] + rows[40, 506]) / 2
        assert (rows[78:82, 504:508] < cutoff).all()
        assert (rows[112:128, 504:508] > cutoff).all()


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


@pytest.mark.parametrize("neighbor", [(y, x) for y in range(3, 6) for x in range(3, 6) if (y, x) != (4, 4)])
@pytest.mark.parametrize("toward", [0, 20])
def test_one_ulp_neighbor_does_not_change_impulse_decision(neighbor, toward):
    rgb = np.full((56, 112, 3), 0.1, np.float32)
    raw = np.full((14, 28), 10, np.float32)
    raw[:, 14:] = 20
    raw[neighbor] = np.nextafter(raw[neighbor], np.float32(toward))
    reference = _map(_scene(rgb, 28, raw))
    raw[4, 4] = 100
    scene = _scene(rgb, 28, raw)
    before = scene[1].content_hash()
    actual = _map(scene)
    assert actual.metadata["corrected_native_sites"] == 1
    assert scene[1].content_hash() == before
    np.testing.assert_array_equal(actual.metric_map_m, reference.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, reference.relative_depth)


def test_off_center_proxy_code_and_remote_small_object_do_not_hide_an_impulse():
    rgb = np.full((56, 112, 3), 0.1, np.float32)
    rgb[12:16, 16:20] = 0.105
    raw = np.full((14, 28), 10, np.float32)
    raw[:, 14:] = 20
    raw[9:11, 20:22] = 51
    control = _map(_scene(rgb, 28, raw))
    raw[4, 4] = 100
    scene = _scene(rgb, 28, raw)
    assert np.unique(scene[2].pixels[3:6, 3:6]).tolist() == [89, 90]
    actual = _map(scene)
    assert actual.metadata["corrected_native_sites"] == 1
    assert actual.metric_map_m[39, 83] == 51
    np.testing.assert_array_equal(actual.metric_map_m, control.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, control.relative_depth)


@pytest.mark.parametrize(
    "kind",
    ["color", "one_code_center", "two_neighbors", "two_ulps", "connected", "unknown_neighbor", "single_plane", "ordinary"],
)
def test_no_geometric_replacement_without_uniform_contradictory_evidence(kind):
    rgb = np.full((56, 112, 3), 0.1, np.float32)
    raw = np.full((14, 28), 10, np.float32)
    if kind != "single_plane":
        raw[:, 14:] = 20
    sky = np.zeros_like(raw, bool)
    raw[4, 4] = 15 if kind == "ordinary" else 100
    if kind == "color":
        rgb[16:20, 16:20] = 0.8
    if kind == "one_code_center":
        rgb[16:20, 16:20] = 0.105
    if kind == "two_neighbors":
        raw[3, 4:6] = np.nextafter(np.float32(10), np.float32(11))
    if kind == "two_ulps":
        raw[3, 4] += 2 * np.spacing(np.float32(10))
    if kind == "connected":
        raw[4, 5] = 100
    if kind == "unknown_neighbor":
        sky[3, 4] = True
    scene = _scene(rgb, 28, raw, sky)
    actual = _map(scene)
    legacy = _map(scene, "guided_bilinear_v7")
    assert actual.metadata["corrected_native_sites"] == 0
    np.testing.assert_array_equal(actual.metric_map_m, legacy.metric_map_m)
    np.testing.assert_array_equal(actual.relative_depth, legacy.relative_depth)
    assert actual.metric_map_m[18, 18] > 10
