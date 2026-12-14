"""Spatially supported photographic guidance for the opt-in V8 finish.

This module only fits exposure offsets. Geometry and calibration retain their
own native samples, validity and reconstruction policies.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from transformation_portal.core.depth_evidence import DepthEvidence
from transformation_portal.lux_depth_v4.photography import restore_depth_with_validity

from . import regional_exposure as regional

_CENTER_INTERVAL = (70, 80)
_MIN_TAIL_EXTENT = 5
_JITTER_MARGIN = 1.5
_MIN_FLANK_BALANCE = 0.2
_FLANK_EPSILON = float(np.finfo(np.float32).eps)
_UNIFORM_JUMP_FRACTION = 1 - regional._MAX_FLANK_FRACTION**2
_LAG_DIVISOR = 16
_MIN_PREDICTION = 1 / 3
_MIN_IMPROVED_QUADRANTS = 3
_MIN_ORDERED_FRACTION = 0.99
_MIN_RESIDUAL_FRACTION = 0.25


def stable_policy() -> dict[str, Any]:
    """Freeze the V8 support, scale, prediction and exposure reference rules."""
    return {
        "method": "connected_native_stable_exposure_v1",
        "support": "strict_majority_four_connected_2x2",
        "minimum_samples": regional._MIN_SAMPLES,
        "minimum_coherence": regional._MIN_COHERENCE,
        "minimum_radius": regional._MIN_RADIUS,
        "step_flank": "full_valid_in_frame_window_each_side",
        "minimum_step_energy": regional._MIN_STEP_ENERGY,
        "maximum_flank_fraction": regional._MAX_FLANK_FRACTION,
        "minimum_flank_balance": _MIN_FLANK_BALANCE,
        "flank_epsilon": _FLANK_EPSILON,
        "uniform_jump_fraction": _UNIFORM_JUMP_FRACTION,
        "minimum_edge_sd": regional._MIN_EDGE_SD,
        "window_radius_divisor": regional._WINDOW_DIVISOR,
        "minimum_noise_ratio": regional._MIN_NOISE_RATIO,
        "normalization": "eight_connected_monotone_path_soft_tails_v1",
        "minimum_tail_extent": _MIN_TAIL_EXTENT,
        "tail_extent": "max_minimum_and_radius_plus_one",
        "tail_jitter": "minimum_directional_median_absolute_second_difference_at_radius",
        "tail_jitter_multiplier": _JITTER_MARGIN,
        "center": "empirical_quantile_integral_v1",
        "center_percentile_interval": list(_CENTER_INTERVAL),
        "minimum_trend_fraction": regional._MIN_TREND,
        "prediction": "leave_one_quadrant_out_vs_training_mean_v1",
        "minimum_prediction_fraction": _MIN_PREDICTION,
        "minimum_improved_quadrants": _MIN_IMPROVED_QUADRANTS,
        "gradient_support": "ordered_two_scale_or_short_residual_v1",
        "lag_divisor": _LAG_DIVISOR,
        "minimum_ordered_fraction": _MIN_ORDERED_FRACTION,
        "minimum_residual_fraction": _MIN_RESIDUAL_FRACTION,
    }


def _path_limit(field: np.ndarray, length: int) -> float:
    """Largest level sustained along a path spanning consecutive rows or columns.

    Propagate the best bottleneck via three adjacent predecessors. A path may
    follow a one-pixel diagonal rail, but cannot loop in a compact cluster or
    cross an invalid sample. Only two frontiers are needed at a time.
    """
    limit = -np.inf
    for values in (field, field.T):
        if values.shape[0] < length:
            continue
        previous = values
        for i in range(1, length):
            current = previous[:-1].copy()
            np.maximum(current[:, 1:], previous[:-1, :-1], out=current[:, 1:])
            np.maximum(current[:, :-1], previous[:-1, 1:], out=current[:, :-1])
            np.minimum(current, values[i:], out=current)
            previous = current
        limit = max(limit, float(previous.max()))
    return limit


def _jitter_margin(raw: np.ndarray, support: np.ndarray, radius: int) -> float:
    """Allow typical scatter around the spatially supported extrema.

    Hard clipping to complete paths alone narrows noisy distributions and
    amplifies their photographic contrast. Use the quieter axis and require
    full valid triplets. A planar step with sparse outliers has zero median.
    """
    estimates = []
    for field, mask in ((raw, support), (raw.T, support.T)):
        complete = ndimage.minimum_filter1d(mask, 2 * radius + 1, axis=0, mode="constant", cval=0)
        valid = complete[radius:-radius]
        if valid.sum() < regional._MIN_SAMPLES:
            continue
        delta = field[: -2 * radius][valid].astype(np.float64)
        delta -= 2 * field[radius:-radius][valid].astype(np.float64)
        delta += field[2 * radius :][valid]
        estimates.append(float(np.median(np.abs(delta), overwrite_input=True)))
    return _JITTER_MARGIN * min(estimates, default=0.0)


def _transition_support(field: np.ndarray, support: np.ndarray, sd: float) -> tuple[float, float, float]:
    """Both stable flanks and coherent cross-frame jumps need complete footprints."""
    radius = regional._window_radius(field.shape)
    width = 4 * radius + 1
    energy = stable = unsupported = edge = 0.0
    for values, valid in ((field, support), (field.T, support.T)):
        pairs = valid[1:] & valid[:-1]
        delta = np.diff(values, axis=0)
        square = np.square(delta)
        energy += float(square.sum(where=pairs))
        full = ndimage.minimum_filter1d(pairs, width, axis=0, mode="constant", cval=0)
        magnitude = np.where(pairs, np.abs(delta), 0.0)
        variation = ndimage.uniform_filter1d(magnitude, width, axis=0, mode="constant") * width
        dominant = variation <= (1 + regional._MAX_FLANK_FRACTION) * magnitude
        # A smooth error patch cut off at a flat wall concentrates energy at
        # its perimeter. Compare both shoulders, excluding the jump itself.
        left = ndimage.uniform_filter1d(magnitude, 2 * radius + 1, axis=0, origin=radius, mode="constant")
        left = left * (2 * radius + 1) - magnitude
        right = variation - magnitude - left
        balanced = np.minimum(left, right) + _FLANK_EPSILON >= _MIN_FLANK_BALANCE * np.maximum(left, right)
        stable += float(square.sum(where=full & dominant & balanced))
        unsupported += float(square.sum(where=pairs & ~(full & balanced) & dominant))
        counts = full.sum(axis=1)
        jumps = np.sum(delta, where=full, axis=1)
        # A genuine transition may have texture on only one surface. In this
        # case require the signed jumps to agree closely along the boundary.
        balanced_count = (full & balanced).sum(axis=1)
        threshold = np.where(
            balanced_count >= regional._MIN_COHERENCE * counts, regional._MIN_COHERENCE, _UNIFORM_JUMP_FRACTION
        )
        coherent = np.square(jumps) >= threshold * counts * square.sum(where=full, axis=1)
        enough = coherent & (counts >= max(regional._MIN_SAMPLES, valid.shape[1] // 2))
        if enough.any():
            edge = max(edge, float(np.max(np.abs(jumps[enough]) / counts[enough])))
    if not energy:
        return 0.0, 0.0, 0.0
    return stable / energy, edge / sd if sd else 0.0, unsupported / energy


def _prediction(field: np.ndarray, support: np.ndarray) -> tuple[float, int, int]:
    """Compare held-out affine predictions with the corresponding training mean.

    A 4x4 matrix of sums of products for each region suffices for fitting
    and scoring all four folds, including irregular masks.
    """
    h, w = field.shape
    regions = []
    for rows in (slice(None, h // 2), slice(h // 2, None)):
        for cols in (slice(None, w // 2), slice(w // 2, None)):
            y, x = np.nonzero(support[rows, cols])
            z = field[rows, cols][y, x]
            data = np.stack((np.ones_like(z), x + (cols.start or 0), y + (rows.start or 0), z))
            regions.append(np.einsum("ij,kj->ik", data, data))
    total = np.sum(regions, axis=0)
    improved = tested = 0
    error = reference = 0.0
    for test in regions:
        train = total - test
        if min(test[0, 0], train[0, 0]) < regional._MIN_SAMPLES:
            continue
        try:
            plane = np.append(np.linalg.solve(train[:3, :3], train[:3, 3]), -1.0)
        except np.linalg.LinAlgError:
            continue
        mean = np.array([train[0, 3] / train[0, 0], 0.0, 0.0, -1.0])
        actual = max(0.0, float(plane @ test @ plane))
        baseline = max(0.0, float(mean @ test @ mean))
        improved += int(actual < baseline)
        tested += 1
        error += actual
        reference += baseline
    return max(0.0, 1.0 - error / reference) if reference else 0.0, improved, tested


def _gradient_support(field: np.ndarray, support: np.ndarray, residual_variance: float) -> tuple[float, float]:
    """Separate ordered slopes and local jitter from coherent broad residuals.

    Compare net displacement with total variation at native and regional
    spacing. A second difference cancels an affine trend and has six times
    the variance of independent jitter. Broad errors leave little energy at
    this spacing even when the overall fitted plane predicts well.
    """
    lag = max(1, max(field.shape) // _LAG_DIVISOR)
    ordered = 1.0
    energy = 0.0
    count = 0
    for distance in ((1, lag) if lag > 1 else (1,)):
        net = variation = 0.0
        for values, mask in ((field, support), (field.T, support.T)):
            if values.shape[0] <= 2 * distance:
                continue
            complete = ndimage.minimum_filter1d(mask, 2 * distance + 1, axis=0, mode="constant", cval=0)
            valid = complete[distance:-distance]
            delta = values[distance:] - values[:-distance]
            net += abs(float(delta[distance:].sum(where=valid) + delta[:-distance].sum(where=valid)))
            variation += float(np.abs(delta[distance:]).sum(where=valid) + np.abs(delta[:-distance]).sum(where=valid))
            if distance == lag:
                energy += float(np.square(delta[distance:] - delta[:-distance]).sum(where=valid))
                count += int(valid.sum())
        ordered = min(ordered, net / variation if variation else 0.0)
    roughness = energy / (6 * count * residual_variance) if count and residual_variance > 0 else 0.0
    return ordered, min(roughness, 1.0)


def _supported_trend(field: np.ndarray, support: np.ndarray, signal: dict[str, Any], sd: float) -> bool:
    """Allow ordered smooth gradients or predictive slopes with local jitter."""
    rows, cols = ndimage.find_objects(support, max_label=1)[0]
    field, support = field[rows, cols], support[rows, cols]
    score, improved, tested = _prediction(field, support)
    ordered, roughness = _gradient_support(field, support, sd**2 * (1 - signal["trend_fraction"]))
    signal.update(
        prediction_fraction=score,
        improved_quadrants=improved,
        tested_quadrants=tested,
        ordered_fraction=ordered,
        residual_fraction=roughness,
    )
    predictable = score >= _MIN_PREDICTION and improved >= _MIN_IMPROVED_QUADRANTS
    smooth = ordered >= _MIN_ORDERED_FRACTION and improved == tested
    return predictable and (smooth or roughness >= _MIN_RESIDUAL_FRACTION)


def _reference(samples: np.ndarray) -> float:
    """Average the empirical quantile function, including fractional endpoints."""
    low, high = (p * samples.size / 100 for p in _CENTER_INTERVAL)
    first, last = int(low), int(np.ceil(high)) - 1
    band = np.partition(samples, (first, last))[first : last + 1]
    integral = band.sum() - (low - first) * band[0] - (last + 1 - high) * band[-1]
    return float(np.clip(integral / (high - low), band[0], band[-1]))


def stable_response(evidence: DepthEvidence) -> tuple[dict[str, Any], np.ndarray | None]:
    """Fit a bounded exposure guide independently of the exported surface."""
    from .photography import _DetailRange

    h, w = evidence.transform.resized_shape
    support = regional._connected_support(evidence.valid_mask[:h, :w])
    if support is None:
        return {"weight": 0.0, "reason": "insufficient_connected_support"}, None
    raw = evidence.native_depth[:h, :w]
    radius = regional._window_radius(support.shape)
    length = max(_MIN_TAIL_EXTENT, radius + 1)
    low = -_path_limit(np.where(support, -raw, -np.inf), length)
    high = _path_limit(np.where(support, raw, -np.inf), length)
    if low > high:
        return {"weight": 0.0, "reason": "insufficient_tail_support"}, None
    margin = _jitter_margin(raw, support, radius) if low < high else 0.0
    samples = np.clip(raw[support].astype(np.float64), low - margin, high + margin).astype(np.float32)
    detail = _DetailRange.from_samples(samples)
    signal = detail.response()
    signal.update(
        connected_samples=int(samples.size),
        tail_extent=length,
        supported_minimum=low,
        supported_maximum=high,
        jitter_margin=margin,
    )
    if not signal["weight"]:
        return signal, None
    field = np.zeros(support.shape, np.float32)
    field[support] = (samples.astype(np.float64) - detail.low) / detail.interpolation_unit
    detail.bound_surface(field, support)
    field = field.astype(np.float64)
    trend, sd = regional._plane_fraction(field, support)
    steps, edge, unsupported = _transition_support(field, support, sd)
    signal.update(trend_fraction=trend, step_energy=steps, edge_sd=edge, unsupported_step_energy=unsupported)
    if steps < regional._MIN_STEP_ENERGY and edge < regional._MIN_EDGE_SD:
        # A masked step can predict distant quadrants even though one flank
        # is missing. The slope route cannot authorize such a boundary.
        if unsupported >= regional._MIN_STEP_ENERGY:
            return {**signal, "weight": 0.0, "reason": "insufficient_step_support"}, None
        if trend < regional._MIN_TREND:
            return {**signal, "weight": 0.0, "reason": "insufficient_coherent_structure"}, None
        if not _supported_trend(field, support, signal, sd):
            return {**signal, "weight": 0.0, "reason": "unconfirmed_spatial_trend"}, None
    guide, signal["smoothed_samples"] = regional._regional_guide(field, support)
    signal["center"] = _reference(guide[support])
    offsets = np.zeros(evidence.shape, np.float32)
    offsets[:h, :w][support] = np.clip(signal["center"] - guide[support], -1.0, 1.0)
    usable = np.zeros(evidence.shape, bool)
    usable[:h, :w] = support
    restored, _ = restore_depth_with_validity(offsets, usable, evidence.transform)
    return signal, np.clip(restored, -1.0, 1.0)
