"""Conservative geometry safeguards for the experimental V8 reconstruction."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from transformation_portal.core.depth_evidence import DepthEvidence
from transformation_portal.core.image_artifact import ImageProxy
from transformation_portal.lux_depth_v4.photography import linear_to_srgb

_EXTREME_RATIO = 2.0
_ANCHOR_MARGIN = 0.03


def surface_policy() -> dict[str, Any]:
    """Describe the geometry-only checks independently of exposure."""
    return {
        "method": "ordered_scanlines_shared_native_anchors_v1",
        "master_halo_pixels": 1,
        "ambiguous_transition": "valid_weighted_bilinear",
        "impulse_guard": "uniform_valid_ring_across_opposite_plateau_v1",
        "minimum_extreme_ratio": _EXTREME_RATIO,
        "plateau_shape": [2, 2],
        "uniform_proxy_shape": [3, 3],
        "anchor_srgb_rms_margin": _ANCHOR_MARGIN,
    }


def supported_surface(evidence: DepthEvidence, proxy: ImageProxy) -> DepthEvidence:
    """Derive a temporary interpolation source without modifying retained arrays.

    Require two distinct spatially supported planes. A singleton must cross
    the *other* plane by a large factor and have a complete constant ring,
    including identical proxy RGB. Preserve ordinary isolated features,
    connected samples, texture, slopes and uncertain border/sky locations.
    """
    raw, valid = evidence.native_depth, evidence.valid_mask
    center, ring = raw[1:-1, 1:-1], raw[:-2, 1:-1]
    candidates = valid[1:-1, 1:-1] & (center != ring)
    for dy in range(3):
        for dx in range(3):
            if dy == dx == 1:
                continue
            window = np.s_[dy : dy + center.shape[0], dx : dx + center.shape[1]]
            candidates &= valid[window] & (raw[window] == ring)
    if not candidates.any():
        return evidence
    plane = raw[:-1, :-1]
    supported = valid[:-1, :-1].copy()
    for window in (np.s_[1:, :-1], np.s_[:-1, 1:], np.s_[1:, 1:]):
        supported &= valid[window] & (raw[window] == plane)
    levels = plane[supported]
    if not levels.size or levels.min() == levels.max():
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
    colors = proxy.pixels[y, x]
    uniform = np.ones(y.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            uniform &= (proxy.pixels[y + dy, x + dx] == colors).all(axis=1)
    if not uniform.any():
        return evidence
    y, x = y[uniform], x[uniform]
    depth = raw.copy()
    depth[y, x] = raw[y - 1, x]
    metric = None
    if evidence.metric_map_m is not None:
        metric = evidence.metric_map_m.copy()
        metric[y, x] = metric[y - 1, x]
    return replace(evidence, native_depth=depth, metric_map_m=metric)


def _scanlines(
    accepted: np.ndarray,
    proposed: np.ndarray,
    midpoint: np.ndarray,
    corners: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: np.ndarray,
    image: np.ndarray,
    colors: tuple[np.ndarray, np.ndarray],
    origin: tuple[int, int],
) -> None:
    """Test individual scanlines from one native center to its neighbor."""
    a, b, c, d = corners
    rising = (a & ~b) | (c & ~d)
    falling = (~a & b) | (~c & d)
    conflict = rising & falling
    # A reversal anywhere on the interval invalidates this scanline. Do
    # not reject all other lines just because an oblique edge moved on them.
    same = np.diff(index) == 0
    delta = np.diff(proposed, axis=1)
    conflict[:, :-1] |= same & (((delta < 0) & rising[:, :-1]) | ((delta > 0) & falling[:, :-1]))
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    ends = np.r_[starts[1:] - 1, len(index) - 1]
    veto = np.logical_or.reduceat(conflict, starts, axis=1)
    # Both intervals sharing a native center must retain that surface on
    # their adjacent ends. This also works at tile seams: each side uses
    # the same two native anchor samples, not a previous tile's output.
    parallel = (a[:, starts] == c[:, starts]) & (b[:, starts] == d[:, starts]) & (a[:, starts] != b[:, starts])
    wrong_start = (proposed[:, starts] < midpoint[:, starts]) != a[:, starts]
    wrong_end = (proposed[:, ends] < midpoint[:, ends]) != b[:, ends]
    checked = parallel & np.logical_or.reduceat(accepted, starts, axis=1)
    for wrong, offsets, direction, side in ((wrong_start, starts, -1, a), (wrong_end, ends, 1, b)):
        lines, runs = np.nonzero(checked & wrong)
        if not lines.size:
            continue
        # The native center may fall between two pixels. An oblique or
        # displaced boundary can still preserve its anchor just across
        # this interval. Look one master pixel into the adjacent interval,
        # including across tile seams. A smaller master may have complete
        # native support but no adjacent master pixel. Abstain in that case.
        columns = offsets[runs]
        adjacent = origin[1] + columns + direction
        available = (adjacent >= 0) & (adjacent < image.shape[1])
        veto[lines[~available], runs[~available]] = True
        if not available.any():
            continue
        lines, runs, columns = lines[available], runs[available], columns[available]
        neighbor = image[origin[0] + lines, adjacent[available]]
        guide = np.clip(linear_to_srgb(neighbor), 0, 1)
        near, far = colors
        near_cost = np.sqrt(np.mean((near[lines, columns] - guide) ** 2, axis=1))
        far_cost = np.sqrt(np.mean((far[lines, columns] - guide) ** 2, axis=1))
        margin = np.where(side[lines, columns], far_cost - near_cost, near_cost - far_cost)
        veto[lines, runs] |= margin < _ANCHOR_MARGIN
    # A smaller master can skip native centers. Address only visited runs.
    run_ids = np.cumsum(np.r_[False, ~same], dtype=np.intp)
    accepted &= ~veto[:, run_ids]


def guard_continuity(
    accepted: np.ndarray,
    selected: np.ndarray,
    bilinear: np.ndarray,
    lower: np.ndarray,
    midpoint: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    image: np.ndarray,
    colors: tuple[np.ndarray, np.ndarray],
    origin: tuple[int, int],
) -> None:
    """Apply the same localized fallback to calibrated and relative selections."""
    proposed = np.where(accepted, selected, bilinear)
    a, b, c, d = lower
    _scanlines(accepted, proposed, midpoint, (a, b, c, d), x0[0], image, colors, origin)
    _scanlines(
        accepted.T,
        proposed.T,
        midpoint.T,
        (a.T, c.T, b.T, d.T),
        y0[:, 0],
        image.swapaxes(0, 1),
        (colors[0].swapaxes(0, 1), colors[1].swapaxes(0, 1)),
        origin[::-1],
    )
