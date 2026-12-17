"""Conservative geometry safeguards for the experimental V8 reconstruction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from transformation_portal.core.depth_evidence import DepthEvidence
from transformation_portal.core.image_artifact import ImageProxy

_EXTREME_RATIO = 2.0
_ANCHOR_MARGIN = 0.03
_RING_ULPS = 1
_RING_RGB_CODES = 1
_MIN_RING_MATCHES = 7
_MAX_CONTINUITY_ROUNDS = 4
MASTER_HALO = 1
SEAM_ROUNDS = 2


def surface_policy() -> dict[str, Any]:
    """Describe the geometry-only checks independently of exposure."""
    return {
        "method": "ordered_scanlines_connected_edge_assignments_v8",
        "transverse_order": "respect_unopposed_supported_native_runs",
        "mixed_boundary": "turn_against_resolved_transverse_neighbor",
        "corner_anchor": "fully_guided_turn_with_retained_uniform_neighbor",
        "final_order": "recheck_both_axes_then_bilinear_unresolved_footprints",
        "maximum_veto_rounds": _MAX_CONTINUITY_ROUNDS,
        "crossing_guard": "four_connected_adjacent_scanline_anchors",
        "anchor_halo_pixels": MASTER_HALO,
        "seam_rounds": SEAM_ROUNDS,
        "anchor_srgb_rms_margin": _ANCHOR_MARGIN,
        "ambiguous_transition": "valid_weighted_bilinear",
        "impulse_guard": "consensus_valid_ring_across_opposite_plateau_v2",
        "minimum_extreme_ratio": _EXTREME_RATIO,
        "plateau_shape": [3, 3],
        "proxy_ring_shape": [3, 3],
        "minimum_exact_ring_matches": _MIN_RING_MATCHES,
        "maximum_ring_deviation_ulps": _RING_ULPS,
        "maximum_ring_rgb_code_deviation": _RING_RGB_CODES,
    }


def supported_surface(evidence: DepthEvidence, proxy: ImageProxy) -> DepthEvidence:
    """Derive a temporary interpolation source without modifying retained arrays.

    Require two distinct spatially supported planes. A singleton must cross
    the *other* plane by a large factor and have a complete valid ring.
    Seven neighbors must agree exactly on depth and match the center RGB.
    Permit one neighbor a single float32 step or RGB code of scatter. A
    contrast at the center itself, even one code, protects the feature.
    """
    raw, valid = evidence.native_depth, evidence.valid_mask
    center = raw[1:-1, 1:-1]
    # With at most one perturbed neighbor, any three ring sites must
    # contain two copies of the true level. Check all eight below.
    left, above, right = raw[1:-1, :-2], raw[:-2, 1:-1], raw[1:-1, 2:]
    ring = np.where((left == above) | (left == right), left, above)
    complete = valid[1:-1, 1:-1].copy()
    matches = np.zeros(center.shape, np.uint8)
    for dy in range(3):
        for dx in range(3):
            if dy == dx == 1:
                continue
            window = np.s_[dy : dy + center.shape[0], dx : dx + center.shape[1]]
            complete &= valid[window]
            matches += raw[window] == ring
    candidates = complete & (center != ring) & (matches >= _MIN_RING_MATCHES)
    if not candidates.any():
        return evidence
    # Demand a complete, flat 3x3 plateau per scene level. A remote 2x2
    # object remains intact without redefining the scene's two extrema.
    levels = center[complete & (center == ring) & (matches == 8)]
    # Positive finite float32 bit patterns are ordered by value. One
    # quantization step alone cannot establish a second scene plane.
    if not levels.size or levels.max().view(np.uint32) - levels.min().view(np.uint32) <= _RING_ULPS:
        return evidence
    low, high = float(levels.min()), float(levels.max())
    y, x = np.nonzero(candidates)
    values = center[y, x].astype(np.float64)
    extreme = ((ring[y, x] == low) & (values >= high * _EXTREME_RATIO)) | (
        (ring[y, x] == high) & (values <= low / _EXTREME_RATIO)
    )
    y, x = y[extreme] + 1, x[extreme] + 1
    if not y.size:
        return evidence
    colors = proxy.pixels[y, x].astype(np.int16)
    uniform = np.ones(y.shape, bool)
    exact = np.zeros(y.shape, np.uint8)
    reference = ring[y - 1, x - 1].view(np.uint32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            difference = np.abs(proxy.pixels[y + dy, x + dx] - colors).max(axis=1)
            bits = raw[y + dy, x + dx].view(np.uint32)
            exact += (difference == 0) & (bits == reference)
            uniform &= difference <= _RING_RGB_CODES
            uniform &= (bits >= reference - _RING_ULPS) & (bits <= reference + _RING_ULPS)
    uniform &= exact >= _MIN_RING_MATCHES
    if not uniform.any():
        return evidence
    y, x = y[uniform], x[uniform]
    # Take both carriers from a matching site, never the noisy neighbor.
    use_above = raw[y - 1, x] == ring[y - 1, x - 1]
    source = np.where(use_above, y - 1, y), np.where(use_above, x, x - 1)
    depth = raw.copy()
    depth[y, x] = raw[source]
    metric = None
    if evidence.metric_map_m is not None:
        metric = evidence.metric_map_m.copy()
        metric[y, x] = metric[source]
    return replace(evidence, native_depth=depth, metric_map_m=metric)


def native_run_order(lower: np.ndarray, budget: int) -> np.ndarray:
    """Propagate a supported turn across one contiguous transverse run."""
    # Unsupported footprints have no lower corners. A transverse footprint
    # has only one axis, so both orientations share one signed native byte.
    result = np.zeros(lower.shape[1:], dtype=np.int8)
    a, b, c, d = lower
    for corners, output in (((a, b, c, d), result), ((a.T, c.T, b.T, d.T), result.T)):
        top, right, bottom, diagonal = corners
        batch = max(1, budget // output.shape[1])
        for start in range(1, len(output) - 1, batch):
            rows = slice(start, min(start + batch, len(output) - 1))
            transverse = (top[rows] == right[rows]) & (bottom[rows] == diagonal[rows]) & (top[rows] != bottom[rows])
            transverse[:, [0, -1]] = False
            if not transverse.any():
                continue
            # Adjacent cells must agree on the shared split. Neither a gap
            # nor a change of depth polarity can carry a turn farther.
            joined = transverse[:, :-1] & transverse[:, 1:] & (top[rows, :-1] == top[rows, 1:])
            y, first = np.nonzero(transverse & ~np.c_[np.zeros(len(joined), bool), joined])
            _, last = np.nonzero(transverse & ~np.c_[joined, np.zeros(len(joined), bool)])
            y += start
            before, after = first - 1, last + 1
            left_turn = (
                (top[y, before] == bottom[y, before])
                & (right[y, before] == top[y, first])
                & (diagonal[y, before] == bottom[y, first])
            )
            right_turn = (
                (right[y, after] == diagonal[y, after])
                & (top[y, after] == right[y, last])
                & (bottom[y, after] == diagonal[y, last])
            )
            # Two turns may bound a genuine rail. A second turn along
            # the perpendicular edge supports an oblique contour.
            column = np.where(left_turn, before, after)
            other = y + np.where(top[y, column] != right[y, column], -1, 1)
            straight = (top[other, column] == bottom[other, column]) & (right[other, column] == diagonal[other, column])
            rising = np.where(left_turn, top[y, before], ~right[y, after])
            for i in np.flatnonzero((left_turn != right_turn) & straight):
                output[y[i], first[i] : last[i] + 1] = 1 if rising[i] else -1
    return result


def _guard_turn_seams(
    veto: np.ndarray,
    accepted: np.ndarray,
    proposed: np.ndarray,
    bilinear: np.ndarray,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: np.ndarray,
    cross_index: np.ndarray,
    exhausted: np.ndarray | None,
    order: np.ndarray | None,
) -> None:
    """Check both sides of a turn against the locally settled neighboring interval."""
    starts = np.r_[0, np.flatnonzero(np.diff(index)) + 1]
    ends = np.r_[starts[1:] - 1, len(index) - 1]
    left, right = ends[:-1], starts[1:]
    eligible = (index[left] + 1 == index[right]) & (accepted[:, left] | accepted[:, right])
    if exhausted is not None:
        # A cell without a stable selection cannot disqualify its neighbor.
        eligible &= ~(exhausted[:, left] | exhausted[:, right])
    rows, seams = np.nonzero(eligible)
    if not rows.size:
        return
    a, b, c, d = corners
    lo, hi = left[seams], right[seams]
    # Both cells must agree on the split edge. Look for a unique
    # turn at either end of the pair. Opposing turns can bound a rail.
    shared = (b[rows, lo] != d[rows, lo]) & (b[rows, lo] == a[rows, hi]) & (d[rows, lo] == c[rows, hi])
    left_turn = a[rows, lo] == c[rows, lo]
    right_turn = b[rows, hi] == d[rows, hi]
    turning = shared & (left_turn != right_turn)
    column = np.where(left_turn, lo, hi)
    rising = (a[rows, column] & ~b[rows, column]) | (c[rows, column] & ~d[rows, column])
    # A seam can be arbitrarily far from the turn. Require matching
    # native direction on both sides before checking a transverse pair.
    along_run = np.zeros_like(turning)
    if order is not None:
        direction = order[rows, lo]
        along_run = shared & ~left_turn & ~right_turn & (direction != 0) & (direction == order[rows, hi])
        rising = np.where(along_run, direction > 0, rising)
    delta = proposed[rows, hi] - proposed[rows, lo]
    reversed_turn = (turning | along_run) & np.where(rising, delta < 0, delta > 0)
    if not reversed_turn.any():
        return
    # A second turn immediately along the other axis supports an oblique
    # contour. Consult only native classes, never a neighbor's later veto.
    above = a[rows, column] != b[rows, column]
    before = np.searchsorted(cross_index, cross_index[rows], side="left") - 1
    after = np.searchsorted(cross_index, cross_index[rows], side="right")
    other = np.clip(np.where(above, before, after), 0, len(cross_index) - 1)
    adjacent = cross_index[other] == cross_index[rows] + np.where(above, -1, 1)
    straight = (a[other, column] == c[other, column]) & (b[other, column] == d[other, column])
    reject = reversed_turn & (along_run | ~adjacent | straight)
    # Either side can still be guided. Reject only samples beyond the
    # opposite fallback depth, so that interpolating one side cannot
    # leave a smaller reversal against a retained sample on the other.
    for i in np.flatnonzero(reject):
        row, seam = rows[i], seams[i]
        for run, neighbor, high in ((seam, hi[i], rising[i]), (seam + 1, lo[i], not rising[i])):
            span = slice(starts[run], ends[run] + 1)
            limit = bilinear[row, neighbor]
            values = proposed[row, span]
            veto[row, span] |= values > limit if high else values < limit


def _scanlines(
    accepted: np.ndarray,
    proposed: np.ndarray,
    midpoint: np.ndarray,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: np.ndarray,
    cross_index: np.ndarray,
    guide: np.ndarray,
    colors: tuple[np.ndarray, np.ndarray],
    *,
    check_anchors: bool,
    order: np.ndarray | None = None,
) -> np.ndarray:
    """Test individual scanlines from one native center to its neighbor."""
    a, b, c, d = corners
    rising = (a & ~b) | (c & ~d)
    falling = (~a & b) | (~c & d)
    # A reversal anywhere on the interval invalidates this scanline. Do
    # not reject all other lines just because an oblique edge moved on them.
    same = np.diff(index) == 0
    delta = np.diff(proposed, axis=1, append=proposed[:, -1:])
    inside = np.r_[same, False]
    up, down = (delta > 0) & inside, (delta < 0) & inside
    conflict = (rising & falling) | (rising & down) | (falling & up)
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    ends = np.r_[starts[1:] - 1, len(index) - 1]
    veto = np.logical_or.reduceat(conflict, starts, axis=1)
    # Across a transverse edge both native rows are constant. An oblique
    # RGB boundary may still move one way, but a turn back within this
    # interval has no support. Count bilinear samples after every veto.
    transverse = (a[:, starts] != c[:, starts]) & ~(rising[:, starts] | falling[:, starts])
    if transverse.any():
        # Check adjacent turns and the direction of the complete supported
        # run. Neither depends on proposals in a distant master tile.
        left, right = np.maximum(starts - 1, 0), np.minimum(ends + 1, len(index) - 1)
        before, after = index[left] + 1 == index[starts], index[right] - 1 == index[ends]
        rise = (before & rising[:, left]) | (after & rising[:, right])
        fall = (before & falling[:, left]) | (after & falling[:, right])
        if order is not None:
            rise |= order[:, starts] > 0
            fall |= order[:, starts] < 0
        climbs = np.logical_or.reduceat(up, starts, axis=1)
        drops = np.logical_or.reduceat(down, starts, axis=1)
        veto |= transverse & ((climbs & drops) | (rise & ~fall & drops) | (fall & ~rise & climbs))
    # A smaller master can skip native centers. Address only visited runs.
    run_ids = np.cumsum(np.r_[False, ~same], dtype=np.intp)
    if not check_anchors:
        return veto[:, run_ids]
    # Two same-group corners support a four-connected native edge. In a
    # turning rail only one side may contain that edge. At least one of
    # the two master samples flanking the edge must retain its assignment.
    # Comparing the other pixel's RGB to this cell's colors is insufficient:
    # opposite backgrounds can each look like the rail from the other side.
    start_edge = a[:, starts] == c[:, starts]
    end_edge = b[:, starts] == d[:, starts]
    wrong_start = start_edge & ((proposed[:, starts] < midpoint[:, starts]) != a[:, starts])
    wrong_end = end_edge & ((proposed[:, ends] < midpoint[:, ends]) != b[:, ends])
    checked = np.logical_or.reduceat(accepted, starts, axis=1)
    guided = np.logical_and.reduceat(accepted, starts, axis=1)
    turns = start_edge != end_edge
    for wrong, offsets, direction, side in ((wrong_start, starts, -1, a), (wrong_end, ends, 1, b)):
        lines, runs = np.nonzero(checked & wrong)
        if not lines.size:
            continue
        columns = offsets[runs]
        other = np.clip(columns + direction, 0, len(index) - 1)
        # At a seam the adjacent assignment comes from the one-pixel halo.
        # Clipped coordinates and skipped native intervals cannot vote.
        adjacent = index[other] == index[columns] + direction
        neighbor = proposed[lines, other]
        threshold = midpoint[lines, columns]
        near = side[lines, columns]
        retained = np.where(near, neighbor < threshold, neighbor > threshold)
        # Retain the RGB margin as a second condition. An interior sample
        # may have the right depth simply because its entire footprint is
        # one surface, even though the stripe hides both sides of the edge.
        rgb = guide[lines, other]
        near_cost = np.sqrt(np.mean((colors[0][lines, columns] - rgb) ** 2, axis=1))
        far_cost = np.sqrt(np.mean((colors[1][lines, columns] - rgb) ** 2, axis=1))
        margin = np.where(near, far_cost - near_cost, near_cost - far_cost)
        # A change of side across consecutive scanlines can leave a
        # supported edge connected only at a corner. An adjacent sample
        # must also support the assignment through that crossing.
        edge = start_edge if direction < 0 else end_edge
        for step in (-1, 1):
            row = np.clip(lines + step, 0, len(checked) - 1)
            shared = edge[row, runs] & (side[row, columns] == near)
            across = proposed[row, other]
            middle = midpoint[row, columns]
            retained &= ~shared | np.where(near, across < middle, across > middle)
        # A right angle can place the RGB transition just beyond a native
        # corner. If the neighboring footprint is a single plateau and
        # retains the required depth, forcing interpolation here can split
        # the transverse edge. Keep the RGB test on straight rails.
        solid = a[lines, other] & b[lines, other] & c[lines, other] & d[lines, other]
        turn = turns[lines, runs]
        opposite = (starts if direction > 0 else ends)[runs]
        previous = np.searchsorted(cross_index, cross_index[lines], side="left") - 1
        following = np.searchsorted(cross_index, cross_index[lines], side="right")
        for row, step in ((previous, -1), (following, 1)):
            row = np.clip(row, 0, len(edge) - 1)
            adjacent_row = cross_index[row] == cross_index[lines] + step
            # A turn on the opposite end must reach the shared corner.
            # Otherwise extending the exemption can simply move a false
            # crossing to the far end of the next native interval.
            inside_row = np.clip(row - step, 0, len(edge) - 1)
            across_turn = (proposed[row, opposite] < threshold) != near
            reaches = ~edge[row, runs] | wrong[inside_row, runs] | across_turn
            turn |= adjacent_row & turns[row, runs] & reaches
        corner = solid & turn & guided[lines, runs]
        veto[lines, runs] |= ~(adjacent & retained & ((margin >= _ANCHOR_MARGIN) | corner))
    return veto[:, run_ids]


def guard_continuity(
    accepted: np.ndarray,
    selected: np.ndarray,
    bilinear: np.ndarray,
    lower: np.ndarray,
    midpoint: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    guide: np.ndarray,
    colors: tuple[np.ndarray, np.ndarray],
    order: np.ndarray | None = None,
) -> None:
    """Apply the same localized fallback to calibrated and relative selections."""
    a, b, c, d = lower
    # Each phase settles both axes within complete cells. Only the first
    # pass reads original color anchors. Between phases, inspect the
    # resulting shared edges before allowing another cell to participate.
    vertical = None if order is None else order.T
    exhausted = None
    for phase in range(SEAM_ROUNDS + 1):
        for step in range(_MAX_CONTINUITY_ROUNDS + 1):
            proposed = np.where(accepted, selected, bilinear)
            veto = _scanlines(
                accepted,
                proposed,
                midpoint,
                (a, b, c, d),
                x0[0],
                y0[:, 0],
                guide,
                colors,
                check_anchors=phase == step == 0,
                order=order,
            )
            veto |= _scanlines(
                accepted.T,
                proposed.T,
                midpoint.T,
                (a.T, c.T, b.T, d.T),
                y0[:, 0],
                x0[0],
                guide.swapaxes(0, 1),
                (colors[0].swapaxes(0, 1), colors[1].swapaxes(0, 1)),
                check_anchors=phase == step == 0,
                order=vertical,
            ).T
            veto &= accepted
            if not veto.any():
                break
            if step == _MAX_CONTINUITY_ROUNDS:
                # The final check still needs a change. Fall back only in the
                # unresolved footprints so neither axis can undo the other.
                rows = np.cumsum(np.r_[False, np.diff(y0[:, 0]) != 0], dtype=np.intp)
                cols = np.cumsum(np.r_[False, np.diff(x0[0]) != 0], dtype=np.intp)
                cells = np.zeros((rows[-1] + 1, cols[-1] + 1), dtype=bool)
                y, x = np.nonzero(veto)
                cells[rows[y], cols[x]] = True
                veto = cells[rows[:, None], cols]
                exhausted = veto if exhausted is None else exhausted | veto
            accepted &= ~veto
        if phase == SEAM_ROUNDS:
            return
        if step == _MAX_CONTINUITY_ROUNDS:
            proposed = np.where(accepted, selected, bilinear)
        veto = np.zeros_like(accepted)
        _guard_turn_seams(veto, accepted, proposed, bilinear, (a, b, c, d), x0[0], y0[:, 0], exhausted, order)
        _guard_turn_seams(
            veto.T,
            accepted.T,
            proposed.T,
            bilinear.T,
            (a.T, c.T, b.T, d.T),
            y0[:, 0],
            x0[0],
            None if exhausted is None else exhausted.T,
            vertical,
        )
        veto &= accepted
        if not veto.any():
            return
        accepted &= ~veto
