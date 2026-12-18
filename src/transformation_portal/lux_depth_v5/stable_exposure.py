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
_PLATEAU_BANDS = ((1, 4), (96, 99))
_BOUNDARY_DENSITY = (0.125, 0.25)
_PLATEAU_COVERAGE = (0.05, 0.075)
_PLATEAU_EXCESS = (0.01, 0.02)
_PLATEAU_TOTAL = (0.625, 0.75)
_PLATEAU_SPAN = (0.5, 0.75)
_PLATEAU_TOLERANCE = (0.01, 0.05)
_PLATEAU_MEMBERSHIP = (0.20, 0.30)
_IMPULSE_GAP = (0.1, 0.25)
_MIN_TAIL_EXTENT = 5
_TAIL_RATIO = (1.0, 2.0)
_TAIL_SEPARATION = (0.5, 1.0)
_JITTER_MARGIN = 1.5
_QUIET_FLANKS = (0.01, 0.02)
_QUIET_JUMP = (0.75, 0.9)
_FLANK_EPSILON = float(np.finfo(np.float32).eps)
_MAX_TRANSITION_DIFFERENCES = 5
_FLANK_FRACTION = (0.1, 0.3)
_FLANK_BALANCE = (0.1, 0.3)
_RAMP_ALLOWANCE = 0.1
_UNIFORM_JUMP_FRACTION = 1 - regional._MAX_FLANK_FRACTION**2
_COHERENCE = (0.4, regional._MIN_COHERENCE)
_EDGE_SD = (0.8, regional._MIN_EDGE_SD)
_FALLBACK_REJECTION = (0.4, regional._MIN_STEP_ENERGY)
_LAG_DIVISOR = 16
_STEP_ENERGY = (regional._MIN_STEP_ENERGY, 0.75)
_SHORT_STEP_DIFFERENCES = 2
_SHORT_SPAN = (_SHORT_STEP_DIFFERENCES, _SHORT_STEP_DIFFERENCES + 1)
_PHASE_UNCERTAINTY = (0.0, 1.0)
_RAMP_ENERGY = (_STEP_ENERGY[1], 1.0)
_PREDICTION = (1 / 3, 0.375)
_MIN_IMPROVED_FRACTION = 0.75
_ORDERED = (0.90, 0.98)
_LINEAR_TOLERANCE = 0.02
_LINEAR_VARIATION = (1 / 3, 2 / 3)
_QUADRATIC = (0.995, 0.999)
_PREDICTIVE_RESIDUAL = (0.05, 0.08)
_REGION_SEPARATION = (1.0, 2.0)
_REGION_COVERAGE = (0.05, 0.125)
_REGION_STEP_ENERGY = (0.01, 0.05)
_REGION_RANGE = (0.08, 0.12)
_REGION_MEMBERSHIP_SPAN = 0.10
_REGION_CAP = 0.5
_QUARTILE_BANDS = ((20, 30), (70, 80))


def stable_policy() -> dict[str, Any]:
    """Freeze the V8 support, scale, prediction and exposure reference rules."""
    return {
        "method": "connected_native_stable_exposure_v13",
        "support": "strict_majority_four_connected_2x2",
        "minimum_samples": regional._MIN_SAMPLES,
        "minimum_coherence": regional._MIN_COHERENCE,
        "minimum_radius": regional._MIN_RADIUS,
        "step_flank": "full_valid_in_frame_window_each_side",
        "transition": "monotone_run_full_flanks_v3",
        "extended_run_flank": "nearest_double_radius_endpoint_excess_over_interior_slope",
        "interior_transition_support": "minimum_interior_rise_fraction_quiet_flank_taper",
        "incomplete_run_veto": "missing_rise_over_local_variation_quiet_flank_taper",
        "coherent_line": "full_valid_count_retained_jump_moments_rms_weight",
        "maximum_transition_differences": _MAX_TRANSITION_DIFFERENCES,
        "flank_fraction_interval": list(_FLANK_FRACTION),
        "flank_balance_interval": list(_FLANK_BALANCE),
        "ramp_minimum_increment_allowance": _RAMP_ALLOWANCE,
        "minimum_step_energy": _STEP_ENERGY[0],
        "full_step_energy": _STEP_ENERGY[1],
        "short_step_differences": _SHORT_STEP_DIFFERENCES,
        "short_span_native_intervals": list(_SHORT_SPAN),
        "phase_flank_to_smallest_increment": list(_PHASE_UNCERTAINTY),
        "phase_energy": "bounded_fractional_endpoints_minimum_interior_slope_v2",
        "phase_short_support": "signed_parallel_axial_and_diagonal_one_radius_complete_flanks",
        "extended_ramp_energy": list(_RAMP_ENERGY),
        "step_confidence": "maximum_short_extended_plateau_or_coherent_edge",
        "fallback_confidence": "maximum_regional_or_trend_times_supported_fraction",
        "fallback_unsupported_energy": list(_FALLBACK_REJECTION),
        "plateau_unsupported_energy": [0.0, regional._MIN_STEP_ENERGY],
        "coherence_balance_and_signed_fraction": list(_COHERENCE),
        "edge_sd_interval": list(_EDGE_SD),
        "maximum_flank_fraction": regional._MAX_FLANK_FRACTION,
        "quiet_flank_fraction": list(_QUIET_FLANKS),
        "quiet_jump_fraction": list(_QUIET_JUMP),
        "coherence_balance": "energy_weighted_quiet_or_balanced_flanks",
        "flank_epsilon": _FLANK_EPSILON,
        "uniform_jump_fraction": _UNIFORM_JUMP_FRACTION,
        "minimum_edge_sd": regional._MIN_EDGE_SD,
        "window_radius_divisor": regional._WINDOW_DIVISOR,
        "minimum_noise_ratio": regional._MIN_NOISE_RATIO,
        "normalization": "eight_connected_monotone_path_soft_tails_v1",
        "plateau_support": "quiet_endpoints_and_distinct_local_interiors",
        "plateau_bands": [list(band) for band in _PLATEAU_BANDS],
        "plateau_span": list(_PLATEAU_SPAN),
        "plateau_boundary_density": list(_BOUNDARY_DENSITY),
        "plateau_level_tolerance": list(_PLATEAU_TOLERANCE),
        "plateau_local_membership": list(_PLATEAU_MEMBERSHIP),
        "sparse_step_support": "complete_5x5_three_eight_connected_samples_v2",
        "sparse_step_gap": list(_IMPULSE_GAP),
        "plateau_minimum_coverage": list(_PLATEAU_COVERAGE),
        "plateau_excess_fraction": list(_PLATEAU_EXCESS),
        "plateau_membership": "fractional_window_limited_to_twice_quiet_area",
        "plateau_total_coverage": list(_PLATEAU_TOTAL),
        "plateau_compensation": "piecewise_linear_cubic_headroom",
        "isolated_in_range": "complete_eight_neighbors_step_and_center_only",
        "isolated_tail": "complete_eight_neighbors_opposite_plane_smoothstep_v1",
        "tail_ratio": list(_TAIL_RATIO),
        "tail_separation_fraction": list(_TAIL_SEPARATION),
        "minimum_tail_extent": _MIN_TAIL_EXTENT,
        "tail_extent": "max_minimum_and_radius_plus_one",
        "tail_jitter": "minimum_directional_median_absolute_second_difference_at_radius",
        "tail_jitter_multiplier": _JITTER_MARGIN,
        "center": "empirical_quantile_integral_v1",
        "center_percentile_interval": list(_CENTER_INTERVAL),
        "prediction": "leave_one_block_out_affine_2x2_quadratic_4x4_vs_training_mean",
        "prediction_fraction": list(_PREDICTION),
        "minimum_improved_fraction": _MIN_IMPROVED_FRACTION,
        "gradient_support": "smoothstep_ordered_quadratic_or_predictive_residual",
        "lag_divisor": _LAG_DIVISOR,
        "minimum_ordered_fraction": _ORDERED[0],
        "full_ordered_fraction": _ORDERED[1],
        "linear_relative_tolerance": _LINEAR_TOLERANCE,
        "linear_variation_fraction": list(_LINEAR_VARIATION),
        "quadratic_prediction": list(_QUADRATIC),
        "predictive_residual": list(_PREDICTIVE_RESIDUAL),
        "regional_support": "complete_window_smooth_range_quartile_bands",
        "regional_percentile_intervals": [list(band) for band in _QUARTILE_BANDS],
        "regional_membership": "smoothstep_native_noise_jitter_or_stable_range",
        "regional_texture": "second_difference_lag_two_regional_confidence_with_step_fade",
        "second_lag_step_fade": [_REGION_CAP, 1.0],
        "regional_separation_full_spans": list(_REGION_SEPARATION),
        "regional_coverage": list(_REGION_COVERAGE),
        "regional_step_energy": list(_REGION_STEP_ENERGY),
        "regional_range_interval": list(_REGION_RANGE),
        "regional_membership_span": _REGION_MEMBERSHIP_SPAN,
        "regional_response_cap": _REGION_CAP,
        "noisy_trend_scale": "one_minus_regional_weight",
    }


def _confidence(value: float, interval: tuple[float, float]) -> float:
    """Interpolate continuously with zero slope at both endpoints."""
    low, high = interval
    t = min(1.0, max(0.0, (value - low) / (high - low)))
    return t * t * (3 - 2 * t)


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


def _taper(values: np.ndarray, interval: tuple[float, float]) -> np.ndarray:
    """Vectorized smoothstep with zero slope at both endpoints."""
    low, high = interval
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _exposure_samples(raw: np.ndarray, support: np.ndarray, low: float, high: float) -> np.ndarray:
    """Limit the influence of an isolated tail on the native exposure fit."""
    clipped = np.clip(raw.astype(np.float64), low, high)
    if low < high:
        outside = support & (clipped != raw)
        if outside.any():
            _attenuate_singletons(raw, support, clipped, outside, low, high)
    return clipped[support].astype(np.float32)


def _attenuate_singletons(
    raw: np.ndarray, support: np.ndarray, clipped: np.ndarray, outside: np.ndarray, low: float, high: float
) -> None:
    """Taper a cross-plane impulse only on a complete, opposite-side ring."""
    complete = ndimage.minimum_filter(support, size=3, mode="constant", cval=0)
    y, x = np.nonzero(outside & complete)
    if not y.size:
        return
    # Work from the original neighbors in both directions. A rail or cluster
    # retains full influence if any neighbor reaches the same end of the span.
    values = raw[y, x].astype(np.float64)
    upper = values > high
    target = np.where(upper, low, high)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                neighbor = clipped[y + dy, x + dx]
                target = np.where(upper, np.maximum(target, neighbor), np.minimum(target, neighbor))
    center = clipped[y, x]
    # Gradual on both axes. Crossing a path limit or moving a neighbor
    # by one representable increment cannot switch the whole correction.
    ratio = np.where(upper, values / high, low / values)
    separation = np.abs(center - target) / (high - low)
    blend = _taper(ratio, _TAIL_RATIO) * _taper(separation, _TAIL_SEPARATION)
    clipped[y, x] += blend * (target - center)


def _parallel_agreement(
    delta: np.ndarray,
    full: np.ndarray,
    variation: np.ndarray,
    radius: int,
    rows: np.ndarray,
    cols: np.ndarray,
    end: int,
    jump: np.ndarray,
    smallest: np.ndarray,
) -> np.ndarray:
    """Find a signed rise on a parallel line, allowing up to 45° of drift."""
    agreement = np.zeros_like(jump)
    signed = np.copysign(jump, delta[rows, cols])
    for step in (-radius, radius):
        other = np.clip(cols + step, 0, delta.shape[1] - 1)
        usable = other == cols + step
        # Both scanlines must have complete flanks. Never bridge a hole
        # between them, even if the displaced endpoints match exactly.
        for distance in range(1, radius):
            between = np.minimum(cols, other) + distance
            between = np.minimum(between, delta.shape[1] - 1)
            usable &= full[rows, between] & full[rows + end, between]
        for shift in (0, -radius, radius):
            start = np.clip(rows + shift, 0, delta.shape[0] - 1 - end)
            valid = usable & (start == rows + shift) & full[start, other] & full[start + end, other]
            parallel = delta[start, other]
            local = variation[start, other]
            if end:
                parallel += delta[start + end, other]
                local = (local + variation[start + end, other]) / 2
            direction = _taper(parallel / signed, _PHASE_UNCERTAINTY)
            similarity = 1 - _taper(np.abs(local - jump) / smallest, _PHASE_UNCERTAINTY)
            agreement = np.maximum(agreement, valid * direction * similarity)
    return agreement


def _flank_agreement(
    jump: np.ndarray, before: np.ndarray, after: np.ndarray, allowance: np.ndarray | float = 0.0
) -> np.ndarray:
    """Treat small variation on either side of a strong jump as quiet.

    A ratio alone can lose all balance when one flat shoulder changes by
    a single float32 increment. Use the same relative test for individual
    transitions and coherent lines, before aggregating their energy.
    """
    balance = (np.minimum(before, after) + allowance + _FLANK_EPSILON) / (np.maximum(before, after) + _FLANK_EPSILON)
    relative = (before + after) / np.maximum(jump, _FLANK_EPSILON)
    quiet = _taper(jump, _QUIET_JUMP) * (1 - _taper(relative, _QUIET_FLANKS))
    return np.maximum(quiet, _taper(balance, _FLANK_BALANCE))


def _run_weights(
    delta: np.ndarray,
    magnitude: np.ndarray,
    full: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    variation: np.ndarray,
    radius: int,
    extra: int,
    pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score complete monotone windows and keep one contribution per pair."""
    weights = np.zeros_like(delta)
    short = np.zeros_like(delta)
    correction = np.zeros_like(delta)
    dominant = np.zeros_like(delta)
    retained = np.ones_like(delta)
    # The widest possible run bounds the jump from above. The original
    # window bounds total variation from below for any longer footprint.
    # Eliminate impossible starts before growing the surviving runs.
    width = _MAX_TRANSITION_DIFFERENCES
    bound = ndimage.uniform_filter1d(magnitude, width, axis=0, origin=-(width // 2), mode="constant")
    rows, cols = np.nonzero((magnitude > 0) & (variation <= (1 + _FLANK_FRACTION[1]) * width * bound))
    jump = smallest = magnitude[rows, cols]
    incomplete = np.where(full[rows, cols], 0.0, jump)
    # Every run still requires its complete native footprint. Inspect only
    # actual samples for holes in the extra margin. A frame boundary has
    # no additional observation to invalidate an otherwise resolved ramp.
    flank = 2 * radius + extra
    observed = None
    if extra and not pairs.all():
        observed = ndimage.minimum_filter1d(pairs, 2 * flank + 1, axis=0, mode="constant", cval=1)
    for end in range(width):
        if end:
            stop = np.minimum(rows + end, len(delta) - 1)
            extend = (rows + end < len(delta)) & (magnitude[stop, cols] > 0) & (delta[rows, cols] * delta[stop, cols] > 0)
            rows, cols = rows[extend], cols[extend]
            increment = magnitude[rows + end, cols]
            jump = jump[extend] + increment
            smallest = np.minimum(smallest[extend], increment)
            incomplete = incomplete[extend] + np.where(full[rows + end, cols], 0.0, increment)
        if not rows.size:
            break
        # Exclude all the differences inside the candidate. Each outer
        # shoulder must still have its own complete in-frame footprint.
        before, after = left[rows, cols], right[rows + end, cols]
        strength = 1 - _taper((before + after) / jump, _FLANK_FRACTION)
        local = np.maximum(jump, jump + before + after)
        missing = incomplete
        if end >= 2:
            # A nearly flat interior separates two rises. Fade the joined
            # candidate, including its veto, without suppressing fractional
            # endpoints or the shorter runs on either side of the plateau.
            slope = np.minimum.reduce([magnitude[rows + k, cols] for k in range(1, end)])
            if observed is not None:
                gap = (incomplete == 0) & ~(observed[rows, cols] & observed[rows + end, cols])
                missing = np.where(gap, jump, incomplete)
                slope = np.where(gap, smallest, slope)
            strength *= _taper(slope / jump, _QUIET_FLANKS)
        else:
            slope = jump / _SHORT_STEP_DIFFERENCES
        # A fractional continuation of a ramp must fade out gradually.
        # Scale the allowance by its smallest increment so a single large
        # jump beside a noisy wall cannot waive the balance requirement.
        allowance = _RAMP_ALLOWANCE * smallest if end else 0.0
        score = strength * _flank_agreement(jump, before, after, allowance)
        # An incomplete run cannot earn support. Its incomplete portion
        # must also be material before it can veto an overlapping, fully
        # supported step. A one-ULP continuation on a flat shoulder is
        # quiet, while a genuine split step still needs both full flanks.
        score[missing > 0] = 0.0
        # Compare the missing rise against all local variation. A shorter
        # overlapping run must not make the same missing increment appear
        # larger simply because it counted the first rise as a shoulder.
        veto = _taper(missing / local, _QUIET_FLANKS)
        if end >= 2 and extra:
            # A fractional endpoint of a sampled linear ramp rises by at
            # most one interior increment. Only a larger rise in the extra
            # flank margin is unexplained. A single or split jump has no
            # independently resolved interior slope to contradict it.
            first, last = magnitude[rows, cols], magnitude[rows + end, cols]
            excess = np.maximum(
                np.where(rows < flank, first - slope, 0.0),
                np.where(rows + end >= len(delta) - flank, last - slope, 0.0),
            )
            # A vanishing endpoint cannot turn an already supported split
            # into a compound veto. Fade support and veto together.
            margin = _taper(excess / local, _QUIET_FLANKS) * _taper(np.minimum(first, last) / jump, _QUIET_FLANKS)
            score *= 1 - margin
            veto = np.maximum(veto, margin)
        retention = 1.0 - strength * veto
        # Where a ramp resolves a full interior increment, divide total
        # variation by the smallest interior slope to include weak tails.
        direct = score
        phase = score * (1 - _taper((before + after) / smallest, _PHASE_UNCERTAINTY))
        if end == 1:
            direct = score * (1 - _taper((jump + before + after) / (jump - smallest), _SHORT_SPAN))
        if end >= 2:
            direct = phase * (1 - _taper((jump + before + after) / slope, _SHORT_SPAN))
            slope = np.minimum(slope, jump / _SHORT_STEP_DIFFERENCES)
        else:
            # One jump and two partial increments can sample the same rise.
            # Without an interior slope, use the two-interval bound only
            # where a parallel scanline corroborates the rise and direction.
            phase *= _parallel_agreement(delta, full, variation, radius, rows, cols, end, jump, smallest)
        for k in range(end + 1):
            index = (rows + k, cols)
            # Integrate d * slope once per pair. A dominant sample above
            # half the local variation can only lose excess energy, while
            # fractional endpoints can recover energy lost to sampling.
            d = magnitude[index]
            excess = d - variation[index] / _SHORT_STEP_DIFFERENCES
            reduction = np.minimum(correction[index], -phase * d * excess)
            recovery = np.maximum(correction[index], phase * d * (slope - d))
            correction[index] = np.where(excess > 0, reduction, recovery)
            weights[index] = np.maximum(weights[index], score)
            short[index] = np.maximum(short[index], direct)
            dominant[index] = np.maximum(dominant[index], strength)
            retained[index] = np.minimum(retained[index], retention)
    weights *= retained
    short *= retained
    correction *= retained
    return weights, short, dominant - weights, retained, correction


def _coherent_edge(
    delta: np.ndarray,
    full: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    retained: np.ndarray,
    sd: float,
) -> tuple[float, float]:
    """Return the strongest signed line amplitude and the strongest supported confidence."""
    counts = full.sum(axis=1)
    enough = counts >= max(regional._MIN_SAMPLES, delta.shape[1] // 2)
    if not enough.any():
        return 0.0, 0.0
    counts = counts[enough]
    # Only validity determines line membership. A vetoed ramp contributes
    # zero amplitude without shrinking the denominator or dropping a line
    # below its minimum count. Use the same attenuation in both moments so
    # a uniformly attenuated line retains its directional agreement.
    weighted = delta * retained
    jumps = weighted.sum(where=full, axis=1)[enough]
    square = np.square(weighted)
    energy = square.sum(where=full, axis=1)[enough]

    # Flat areas elsewhere on this line must not count as balanced
    # evidence for a one-sided jump at the edge of a texture patch.
    agreement = _flank_agreement(np.abs(delta), left, right)
    balanced_energy = (square * agreement).sum(where=full, axis=1)[enough]
    balanced = np.divide(balanced_energy, energy, out=np.zeros_like(energy), where=energy > 0)
    fraction = np.divide(np.square(jumps), counts * energy, out=np.zeros_like(energy), where=energy > 0)

    # Without matching shoulders the jumps have to be nearly uniform.
    # Both the required fraction and the agreement fade continuously.
    required = _UNIFORM_JUMP_FRACTION + _taper(balanced, _COHERENCE) * (_COHERENCE[1] - _UNIFORM_JUMP_FRACTION)
    agreement = _taper(fraction / required, (_COHERENCE[0] / _COHERENCE[1], 1.0))
    amplitude = agreement * np.abs(jumps) / counts

    # Uniform attenuation cancels out of directional agreement. A small
    # frame SD can then promote a mostly vetoed line to full confidence.
    # Apply the surviving RMS fraction once, outside SD normalization.
    # Combine both per line so another line cannot lend it support.
    np.square(delta, out=square)
    original = square.sum(where=full, axis=1)[enough]
    ratio = np.sqrt(np.divide(energy, original, out=np.zeros_like(energy), where=original > 0))
    relative = np.divide(amplitude, sd * ratio, out=np.zeros_like(amplitude), where=ratio > 0)
    confidence = ratio * _taper(relative, _EDGE_SD)
    return float(amplitude.max()), float(confidence.max())


def _transition_support(
    field: np.ndarray,
    support: np.ndarray,
    sd: float,
    *,
    signal: dict[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    """Both stable flanks and coherent cross-frame jumps need complete footprints."""
    radius = regional._window_radius(field.shape)
    width = 4 * radius + 1
    nearest = (2 * min(field.shape) + regional._WINDOW_DIVISOR // 2) // regional._WINDOW_DIVISOR
    extra = max(0, nearest - 2 * radius)
    energy = stable = short = unsupported = edge = boundary = coherent = 0.0
    for values, valid in ((field, support), (field.T, support.T)):
        pairs = valid[1:] & valid[:-1]
        delta = np.diff(values, axis=0)
        square = np.square(delta)
        full = ndimage.minimum_filter1d(pairs, width, axis=0, mode="constant", cval=0)
        magnitude = np.where(pairs, np.abs(delta), 0.0)
        variation = ndimage.uniform_filter1d(magnitude, width, axis=0, mode="constant") * width
        # A smooth error patch cut off at a flat wall concentrates energy at
        # its perimeter. Compare both shoulders, excluding the jump itself.
        left = ndimage.uniform_filter1d(magnitude, 2 * radius + 1, axis=0, origin=radius, mode="constant")
        left = left * (2 * radius + 1) - magnitude
        right = variation - magnitude - left
        supported, direct, rejected, retained, adjusted = _run_weights(
            delta, magnitude, full, left, right, variation, radius, extra, pairs
        )
        # Integrate the supported absolute rise across both axes. Dividing
        # by image length keeps a sampled boundary's contribution stable
        # when its resolution doubles or one jump splits into two.
        # Small texture steps elsewhere cannot corroborate a masked jump.
        # Each positive direct score already has both complete flanks.
        i, j = np.nonzero(direct)
        flank = 2 * radius
        rise = np.sign(delta[i, j]) * (values[i + 1 + flank, j] - values[i - flank, j])
        boundary += float((magnitude[i, j] * direct[i, j] * _taper(rise, _PLATEAU_SPAN)).sum())
        adjusted += square
        energy += float(adjusted.sum(where=pairs))
        stable += float((adjusted * supported).sum())
        short += float((adjusted * direct).sum())
        unsupported += float((adjusted * rejected).sum())
        if sd:
            amplitude, confidence = _coherent_edge(delta, full, left, right, retained, sd)
            edge = max(edge, amplitude)
            coherent = max(coherent, confidence)
    if signal is not None:
        signal["short_boundary_density"] = boundary / sum(field.shape)
        signal["coherent_weight"] = coherent
    if not energy:
        return 0.0, 0.0, 0.0, 0.0
    return stable / energy, short / energy, edge / sd if sd else 0.0, unsupported / energy


def _prediction(field: np.ndarray, support: np.ndarray, *, quadratic: bool = False) -> tuple[float, int, int]:
    """Compare held-out surface predictions with the corresponding training mean.

    Use smaller held-out blocks for the higher-order fit so that each fold
    retains enough surrounding curvature. Only small matrices of sums of
    products survive between folds, including for irregular masks.
    """
    h, w = field.shape
    regions = []
    blocks = 4 if quadratic else 2
    for i in range(blocks):
        rows = slice(i * h // blocks, (i + 1) * h // blocks)
        for j in range(blocks):
            cols = slice(j * w // blocks, (j + 1) * w // blocks)
            yy, xx = np.nonzero(support[rows, cols])
            z = field[rows, cols][yy, xx]
            x, y = (xx + cols.start + 0.5) / w - 0.5, (yy + rows.start + 0.5) / h - 0.5
            terms = (x * x, x * y, y * y) if quadratic else ()
            data = np.stack((np.ones_like(z), x, y, *terms, z))
            regions.append(np.einsum("ij,kj->ik", data, data))
    total = np.sum(regions, axis=0)
    improved = tested = 0
    error = reference = 0.0
    for test in regions:
        train = total - test
        if min(test[0, 0], train[0, 0]) < regional._MIN_SAMPLES:
            continue
        try:
            fit = np.append(np.linalg.solve(train[:-1, :-1], train[:-1, -1]), -1.0)
        except np.linalg.LinAlgError:
            continue
        mean = np.zeros_like(fit)
        mean[0], mean[-1] = train[0, -1] / train[0, 0], -1.0
        actual = max(0.0, float(fit @ test @ fit))
        baseline = max(0.0, float(mean @ test @ mean))
        improved += int(actual < baseline)
        tested += 1
        error += actual
        reference += baseline
    return max(0.0, 1.0 - error / reference) if reference else 0.0, improved, tested


def _gradient_support(field: np.ndarray, support: np.ndarray, residual_variance: float) -> tuple[float, float, float]:
    """Separate ordered slopes and local jitter from coherent broad residuals.

    Compare net displacement with total variation at native and regional
    spacing. A second difference cancels an affine trend and has six times
    the variance of independent jitter. Broad errors leave little energy at
    this spacing even when the overall fitted plane predicts well.
    """
    lag = max(1, max(field.shape) // _LAG_DIVISOR)
    ordered = 1.0
    energy = linear = total = 0.0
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
                second = delta[distance:] - delta[:-distance]
                energy += float(np.square(second).sum(where=valid))
                count += int(valid.sum())
                # A broad noise field can be almost monotone. Require most
                # of a clipped slope's variation to have locally equal
                # increments. Flat stretches contribute no evidence.
                change = np.abs(delta[distance:]) + np.abs(delta[:-distance])
                straight = valid & (np.abs(second) <= _LINEAR_TOLERANCE * change)
                linear += float(change.sum(where=straight))
                total += float(change.sum(where=valid))
        ordered = min(ordered, net / variation if variation else 0.0)
    roughness = energy / (6 * count * residual_variance) if count and residual_variance > 0 else 0.0
    return ordered, min(roughness, 1.0), linear / total if total else 0.0


def _trend_weight(field: np.ndarray, support: np.ndarray, signal: dict[str, Any], sd: float) -> float:
    """Fade between ordered slopes, predictable curvature and noisy trends."""
    rows, cols = ndimage.find_objects(support, max_label=1)[0]
    field, support = field[rows, cols], support[rows, cols]
    score, improved, tested = _prediction(field, support)
    curved, better, blocks = _prediction(field, support, quadratic=True)
    ordered, roughness, linear = _gradient_support(field, support, sd**2 * (1 - signal["trend_fraction"]))
    signal.update(
        prediction_fraction=score,
        improved_quadrants=improved,
        tested_quadrants=tested,
        quadratic_prediction_fraction=curved,
        improved_blocks=better,
        tested_blocks=blocks,
        ordered_fraction=ordered,
        linear_variation_fraction=linear,
        residual_fraction=roughness,
    )
    if improved < 4 * _MIN_IMPROVED_FRACTION:
        score = 0.0
    if better < 16 * _MIN_IMPROVED_FRACTION:
        curved = 0.0
    # Order can confirm a clipped slope. A curved surface can reverse
    # direction, but must predict unseen regions very accurately on its own.
    smooth = _confidence(ordered, _ORDERED) * _confidence(linear, _LINEAR_VARIATION) * _confidence(score, _PREDICTION)
    # Neither residual energy alone (white noise) nor prediction alone
    # (broad correlated drift) establishes a noisy trend.
    prediction = max(score, curved)
    noisy = _confidence(prediction, _PREDICTION) * _confidence(prediction * roughness, _PREDICTIVE_RESIDUAL)
    # Where separate surfaces are well supported, residual energy also
    # comes from their discontinuities. Discount the jitter interpretation.
    return max(smooth, _confidence(curved, _QUADRATIC), noisy * (1.0 - signal["region_weight"]))


def _region_weight(field: np.ndarray, support: np.ndarray, samples: np.ndarray, signal: dict[str, Any]) -> float:
    """Allow a limited response on well-separated, locally stable surfaces."""
    # Check separation in native units first. Normalizing a noisy wall to
    # [0, 1] can manufacture a plausible near/far split.
    lower, upper = (_quantile_average(samples, band) for band in _QUARTILE_BANDS)
    separation = float(upper - lower) / signal["full_response_span"]
    signal["region_separation"] = separation
    contrast = _confidence(separation, _REGION_SEPARATION) * _confidence(signal["step_energy"], _REGION_STEP_ENERGY)
    if not contrast:
        return 0.0
    size = 2 * regional._window_radius(field.shape) + 1
    complete = ndimage.minimum_filter(support, size=size, mode="constant", cval=0)
    span = ndimage.maximum_filter(field, size=size) - ndimage.minimum_filter(field, size=size)
    # Repeated slats can put every window at the same range. Fade their
    # contribution to coverage together, keeping incomplete windows out.
    eligible = complete & (span < _REGION_RANGE[1])
    stability = 1.0 - _taper(span[eligible], _REGION_RANGE)
    # A wall can occupy the entire quartile. Let its membership fade over
    # a noise interval instead of excluding every tied sample at once.
    width = max(signal["noise_floor"], signal["jitter_margin"], _REGION_MEMBERSHIP_SPAN * signal["full_response_span"])
    width = min(width, (upper - lower) / 2)
    values = samples[eligible[support]].astype(np.float64)
    near = (stability * _taper(lower - values, (-width, 0.0))).sum()
    far = (stability * _taper(values - upper, (-width, 0.0))).sum()
    coverage = float(min(near, far)) / samples.size
    signal["region_coverage"] = coverage
    return _REGION_CAP * contrast * _confidence(coverage, _REGION_COVERAGE)


def _second_lag_weight(step_weight: float, region_weight: float) -> float:
    """Fade the wider stencil as direct steps take over from regional support."""
    # Once step confidence exceeds the regional cap it dominates every
    # regional response. Reach zero smoothly before the regional estimate
    # can be omitted at saturation, even when rounding toggles that shortcut.
    return (region_weight / _REGION_CAP) * (1.0 - _confidence(step_weight, (_REGION_CAP, 1.0)))


def _quantile_average(samples: np.ndarray, interval: tuple[int, int]) -> float:
    """Average the empirical quantile function, including fractional endpoints."""
    low, high = (p * samples.size / 100 for p in interval)
    first, last = int(low), int(np.ceil(high)) - 1
    band = np.partition(samples, (first, last))[first : last + 1].astype(np.float64, copy=False)
    integral = band.sum() - (low - first) * band[0] - (last + 1 - high) * band[-1]
    return float(np.clip(integral / (high - low), band[0], band[-1]))


def _plateau_response(field: np.ndarray, support: np.ndarray, short_boundary_density: float) -> tuple[float, float]:
    """Measure a boundary by length and locally stable surfaces by area.

    A remote patch contributes a grid-dependent number of squared differences.
    Compare short, supported changes against image dimensions instead. Only
    use that estimate when the extremes are supported and most windows
    are quiet, including those at intermediate depths.
    """
    if short_boundary_density <= _BOUNDARY_DENSITY[0]:
        return 0.0, 1.0
    size = 2 * regional._window_radius(field.shape) + 1
    # Rank complete interiors, not raw tails. The rank bands end below
    # the minimum area required from either plane. A missing neighbor or
    # an out-of-frame sample expands the window to the full unit range.
    high = ndimage.maximum_filter(np.where(support, field, 1.0), size=size, mode="constant", cval=1.0)
    low = ndimage.minimum_filter(np.where(support, field, 0.0), size=size, mode="constant", cval=0.0)
    near = _quantile_average(high[support], _PLATEAU_BANDS[0])
    far = _quantile_average(low[support], _PLATEAU_BANDS[1])
    span = far - near
    confidence = _confidence(span, _PLATEAU_SPAN) * _confidence(short_boundary_density, _BOUNDARY_DENSITY)
    if not confidence:
        return 0.0, 1.0
    count = np.count_nonzero(support)

    # Measure excursions outside the two planes by area, independent of
    # how many native gradients happen to resolve the remote texture.
    excess = np.maximum(np.maximum(near - field, field - far), 0.0)
    confidence *= 1 - _confidence(float(excess.sum(where=support) / (count * span)), _PLATEAU_EXCESS)

    def endpoint_area(level: float) -> float:
        error = np.maximum(high - level, level - low) / span
        # A sloping wall can span many times its local variation. Measure
        # quietness over a complete local window near this endpoint.
        membership = 1 - _taper(error, _PLATEAU_MEMBERSHIP)
        quiet = float((membership * local_stability).sum(where=support) / count)
        # A partial endpoint contributes fractional area as the edge moves.
        # At least half of each plane must still be quiet interior.
        area = float((1 - _taper(error, (0.0, 1.0))).sum(where=support) / count)
        return min(2 * quiet, area)

    local_stability = 1 - _taper((high - low) / span, _PLATEAU_TOLERANCE)
    confidence *= _confidence(min(endpoint_area(near), endpoint_area(far)), _PLATEAU_COVERAGE)
    # Count each quiet window once. A recessed surface contributes to
    # total support without having to resemble either extreme.
    coverage = float(local_stability.sum(where=support) / count)
    confidence *= _confidence(coverage, _PLATEAU_TOTAL)
    return confidence, span


def _plateau_offsets(delta: np.ndarray, weight: float, span: float) -> np.ndarray:
    """Compensate for texture beyond the planes without clipping fine tails."""
    if not weight:
        return delta
    # With tail fraction t the two linear segments meet at (1-t,1-t³).
    # The slope beyond the planes stays positive for every nonempty tail.
    tail = 1.0 - span
    distance = np.abs(delta)
    rise = np.minimum(tail * (1 + tail) * distance, (1 - tail**2) * (1 - distance))
    return delta + weight * np.copysign(rise, delta)


def _confidence_field(field: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Reduce isolated jumps for confidence and centering only, preserving local offsets."""
    # Every neighbor must lie across the span. Start on one axis to
    # avoid allocating full-frame extrema on almost flat inputs.
    center = field[1:-1, 1:-1]
    cutoff = _TAIL_SEPARATION[0]
    y, x = np.nonzero(
        (np.abs(center - field[:-2, 1:-1]) > cutoff) & (np.abs(center - field[2:, 1:-1]) > cutoff) & support[1:-1, 1:-1]
    )
    if not y.size:
        return field
    y += 1
    x += 1
    values = field[y, x]
    direction = np.sign(values - field[y - 1, x])
    distance = np.abs(values - field[y - 1, x])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                neighbor = field[y + dy, x + dx]
                delta = direction * (values - neighbor)
                distance = np.minimum(distance, np.where(support[y + dy, x + dx], delta, 0))
    selected = distance > cutoff
    if not selected.any():
        return field
    clean = field.copy()
    gap = distance[selected]
    clean[y[selected], x[selected]] -= direction[selected] * gap * _taper(gap, _TAIL_SEPARATION)
    return clean


def _sparse_step_field(field: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Limit isolated single and paired returns in the exposure fit only.

    A line through the center has two neighbors. At a line endpoint its
    continuation reaches the outer ring. Keep either form of support,
    including diagonal paths. Never infer isolation across invalid samples.
    """
    center = field[2:-2, 2:-2]
    cutoff = _IMPULSE_GAP[0]
    # With at most one close neighbor, either both vertical or both
    # horizontal neighbors are separated from the center.
    vertical = (np.abs(center - field[1:-3, 2:-2]) > cutoff) & (np.abs(center - field[3:-1, 2:-2]) > cutoff)
    horizontal = (np.abs(center - field[2:-2, 1:-3]) > cutoff) & (np.abs(center - field[2:-2, 3:-1]) > cutoff)
    y, x = np.nonzero(vertical | horizontal)
    if not y.size:
        return field
    y += 2
    x += 2
    complete = ndimage.minimum_filter(support, size=5, mode="constant", cval=0)[y, x]
    y, x = y[complete], x[complete]
    if not y.size:
        return field
    inner = {(i, j): field[y + i, x + j] for i in range(-1, 2) for j in range(-1, 2) if i or j}
    near = np.stack(tuple(inner.values()))
    near.sort(axis=0)
    low, high = near[1], near[-2]
    # An endpoint needs two consecutive eight-connected samples. The less
    # extreme one limits each path, so a distant return cannot span a gap.
    for i in range(-2, 3):
        for j in range(-2, 3):
            if max(abs(i), abs(j)) != 2:
                continue
            outer = field[y + i, x + j]
            for (dy, dx), bridge in inner.items():
                if max(abs(i - dy), abs(j - dx)) == 1:
                    np.minimum(low, np.maximum(bridge, outer), out=low)
                    np.maximum(high, np.minimum(bridge, outer), out=high)
    values = field[y, x]
    gap = values - np.clip(values, low, high)
    result = field.copy()
    result[y, x] -= gap * _taper(np.abs(gap), _IMPULSE_GAP)
    return result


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
    samples = _exposure_samples(raw, support, low - margin, high + margin)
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
    scored = _confidence_field(_sparse_step_field(field, support), support)
    trend, sd = regional._plane_fraction(scored, support)
    steps, short, edge, unsupported = _transition_support(scored, support, sd, signal=signal)
    signal.update(
        trend_fraction=trend, step_energy=steps, short_step_energy=short, edge_sd=edge, unsupported_step_energy=unsupported
    )
    # Wider runs offer more chances to explain unrelated texture. Require
    # stronger agreement before they can authorize a frame-wide edit.
    step_weight = max(_confidence(short, _STEP_ENERGY), _confidence(steps, _RAMP_ENERGY))
    plateau, span = _plateau_response(scored, support, signal["short_boundary_density"])
    plateau *= 1.0 - _confidence(unsupported, (0.0, regional._MIN_STEP_ENERGY))
    signal.update(plateau_weight=plateau, plateau_span=span)
    coherent = signal.get("coherent_weight", 0.0)
    step_weight = max(step_weight, plateau, coherent)
    fallback = 1.0 - _confidence(unsupported, _FALLBACK_REJECTION)
    signal.update(step_weight=step_weight, coherent_weight=coherent, fallback_weight=fallback)
    if step_weight < 1.0:
        # A masked step can predict distant quadrants even though one flank
        # is missing. The slope route cannot authorize such a boundary.
        if not fallback and not step_weight:
            return {**signal, "weight": 0.0, "reason": "insufficient_step_support"}, None
        signal["region_weight"] = _region_weight(field, support, samples, signal)
        signal["trend_weight"] = _trend_weight(field, support, signal, sd)
        signal["weight"] *= max(step_weight, fallback * max(signal["trend_weight"], signal["region_weight"]))
        if not signal["weight"]:
            return {**signal, "reason": "unconfirmed_spatial_trend"}, None
    lag_weight = _second_lag_weight(step_weight, fallback * signal.get("region_weight", 0.0))
    signal["second_lag_weight"] = lag_weight
    guide, signal["smoothed_samples"] = regional._regional_guide(field, support, second_lag_weight=lag_weight)
    signal["center"] = _quantile_average(_confidence_field(guide, support)[support], _CENTER_INTERVAL)
    offsets = np.zeros(evidence.shape, np.float32)
    offsets[:h, :w][support] = np.clip(_plateau_offsets(signal["center"] - guide[support], plateau, span), -1.0, 1.0)
    usable = np.zeros(evidence.shape, bool)
    usable[:h, :w] = support
    restored, _ = restore_depth_with_validity(offsets, usable, evidence.transform)
    return signal, np.clip(restored, -1.0, 1.0)
