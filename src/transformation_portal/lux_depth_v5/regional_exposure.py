"""Native spatial evidence for the experimental retained V7 exposure response.

This guide drives exposure only. It never normalizes or repairs the exported surface.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from transformation_portal.core.depth_evidence import DepthEvidence
from transformation_portal.lux_depth_v4.photography import restore_depth_with_validity

_MIN_SAMPLES = 16
_MIN_COHERENCE = 0.5
_MIN_RADIUS = 2
_MIN_TREND = 1 / 3
_MIN_STEP_ENERGY = 0.5
_MAX_FLANK_FRACTION = 0.2
_MIN_EDGE_SD = 1.0
_TAIL_SUPPORT = 4
_WINDOW_DIVISOR = 64
_MIN_NOISE_RATIO = 0.5
_CENTER_PERCENTILE = 75


def regional_policy() -> dict[str, Any]:
    """Freeze every operator choice independently of previous recipes."""
    return {
        "method": "connected_native_regional_exposure_v1",
        "support": "strict_majority_four_connected_2x2",
        "minimum_samples": _MIN_SAMPLES,
        "minimum_coherence": _MIN_COHERENCE,
        "minimum_radius": _MIN_RADIUS,
        "step_flank": "full_window_each_side",
        "minimum_trend_fraction": _MIN_TREND,
        "minimum_step_energy": _MIN_STEP_ENERGY,
        "maximum_flank_fraction": _MAX_FLANK_FRACTION,
        "window_radius_divisor": _WINDOW_DIVISOR,
        "minimum_noise_ratio": _MIN_NOISE_RATIO,
        "center_percentile": _CENTER_PERCENTILE,
        "normalization": "supported_native_soft_tails_v1",
        "tail_samples": _TAIL_SUPPORT,
        "minimum_edge_sd": _MIN_EDGE_SD,
    }


def _connected_support(valid: np.ndarray) -> np.ndarray | None:
    """Require contiguous area, never just coincident endpoints at a chosen lag."""
    count = int(valid.sum())
    if count < _MIN_SAMPLES:
        return None
    if count == valid.size and min(valid.shape) >= 2:
        return valid
    supported = ndimage.binary_opening(valid, structure=np.ones((2, 2), bool))
    labels, n = ndimage.label(supported)
    if not n:
        return None
    sizes = np.bincount(labels.ravel())
    largest = int(sizes[1:].argmax()) + 1
    if sizes[largest] < _MIN_SAMPLES or 2 * sizes[largest] <= count:
        return None
    return labels == largest


def _plane_fraction(field: np.ndarray, support: np.ndarray) -> tuple[float, float]:
    """Return the explained variance of an affine fit and native standard deviation."""
    y, x = np.nonzero(support)
    z = field[support]
    z -= z.mean()
    total = np.square(z).sum()
    if not total:
        return 0.0, 0.0
    dx, dy = x - x.mean(), y - y.mean()
    xx, yy, xy = np.square(dx).sum(), np.square(dy).sum(), (dx * dy).sum()
    xz, yz = (dx * z).sum(), (dy * z).sum()
    determinant = xx * yy - xy * xy
    fitted = (xz * xz * yy + yz * yz * xx - 2 * xz * yz * xy) / determinant if determinant > 0 else 0.0
    return float(np.clip(fitted / total, 0, 1)), float(np.sqrt(total / z.size))


def _window_radius(shape: tuple[int, int]) -> int:
    return max(_MIN_RADIUS, min(shape) // _WINDOW_DIVISOR)


def _transition_support(field: np.ndarray, support: np.ndarray, sd: float) -> tuple[float, float]:
    """Test local plateaus and coherent jumps across longer noisy boundaries.

    Score sharp steps in either direction, including those on oblique panels.
    A lone spike has no stable flank on its other side. For a noisy step the
    signed jump must persist across adjacent pairs with consistent direction.
    """
    energy = stable = edge = 0.0
    width = 4 * _window_radius(field.shape) + 1
    for values, valid in ((field, support), (field.T, support.T)):
        pairs = valid[1:] & valid[:-1]
        delta = np.diff(values, axis=0)
        square = np.square(delta)
        energy += float(square.sum(where=pairs))
        # A sharp boundary around a smooth noise patch can look like a step
        # over one sample. Verify low total variation on both flanks over
        # the same spatial scale as the regional noise estimate.
        magnitude = np.abs(delta)
        variation = ndimage.uniform_filter1d(magnitude, width, axis=0, mode="constant") * width
        contiguous = ndimage.minimum_filter1d(pairs, width, axis=0, mode="nearest")
        stable_step = contiguous & (variation <= (1 + _MAX_FLANK_FRACTION) * magnitude)
        stable += float(square[1:-1].sum(where=stable_step[1:-1]))
        counts = pairs.sum(axis=1)
        jumps = np.sum(delta, where=pairs, axis=1)
        # At least half the pair energy must agree with the mean jump.
        coherent = np.square(jumps) >= _MIN_COHERENCE * counts * square.sum(where=pairs, axis=1)
        enough = coherent & (counts >= max(_MIN_SAMPLES, valid.shape[1] // 2))
        if enough.any():
            edge = max(edge, float(np.max(np.abs(jumps[enough]) / counts[enough])))
    return stable / energy if energy else 0.0, edge / sd if sd else 0.0


def _window_noise(field: np.ndarray, size: int, kernel: list[float]) -> np.ndarray:
    """Estimate local noise power from centered second differences along both axes."""
    noise = np.zeros_like(field)
    for axis in (0, 1):
        diff = ndimage.convolve1d(field, kernel, axis=axis, mode="nearest")
        magnitude = ndimage.uniform_filter(np.abs(diff), size=size, mode="nearest")
        noise += np.square(magnitude) * (np.pi / 24)
    return noise


def _regional_guide(field: np.ndarray, support: np.ndarray, *, second_lag_weight: float = 0.0) -> tuple[np.ndarray, int]:
    """Estimate noise inside overlapping windows instead of pooling flat areas.

    For independent Gaussian noise a centered second difference has six
    times the input variance. Its mean absolute value is sqrt(12/pi)
    times the input standard deviation. Average magnitudes before squaring
    so a sparse transition in a corner cannot dominate the entire window.
    Only complete native footprints are eligible for smoothing.
    """
    radius = _window_radius(field.shape)
    size = 2 * radius + 1
    complete = ndimage.minimum_filter(support, size=size + 2, mode="nearest")
    mean = ndimage.uniform_filter(field, size=size, mode="nearest")
    variance = ndimage.uniform_filter(np.square(field), size=size, mode="nearest") - np.square(mean)
    noise = _window_noise(field, size, [1.0, -2.0, 1.0])
    eligible = complete & (variance > np.finfo(float).eps)
    noisy = eligible & (noise >= _MIN_NOISE_RATIO * variance)
    count = int(noisy.sum())
    if second_lag_weight:
        # A finer grid can resolve a periodic texture that looked like jitter
        # at the coarser pitch. Test the wider stencil on the original field,
        # with its own support check, and never smooth a sample twice.
        complete = ndimage.minimum_filter(support, size=size + 4, mode="nearest")
        wider = _window_noise(field, size, [1.0, 0.0, -2.0, 0.0, 1.0])
        extra = eligible & complete & ~noisy & (wider >= _MIN_NOISE_RATIO * variance)
        field[extra] += second_lag_weight * (mean[extra] - field[extra])
        count += int(extra.sum())
    field[noisy] = mean[noisy]
    return field, count


def supported_samples(evidence: DepthEvidence) -> tuple[np.ndarray, np.ndarray] | None:
    """Cap the unsupported tails before fitting an independent exposure scale."""
    h, w = evidence.transform.resized_shape
    support = _connected_support(evidence.valid_mask[:h, :w])
    if support is None:
        return None
    raw = evidence.native_depth[:h, :w]
    samples = raw[support]
    ordered = np.partition(samples, [_TAIL_SUPPORT - 1, samples.size - _TAIL_SUPPORT])
    samples = np.clip(samples, ordered[_TAIL_SUPPORT - 1], ordered[-_TAIL_SUPPORT])
    return support, samples


def regional_offsets(
    evidence: DepthEvidence, field: np.ndarray, support: np.ndarray, signal: dict[str, Any]
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Derive bounded signed exposure offsets from supported native samples."""
    h, w = support.shape
    field = field.astype(np.float64)
    trend, sd = _plane_fraction(field, support)
    steps, edge = _transition_support(field, support, sd)
    signal.update(trend_fraction=trend, step_energy=steps, edge_sd=edge)
    if trend < _MIN_TREND and steps < _MIN_STEP_ENERGY and edge < _MIN_EDGE_SD:
        return {**signal, "weight": 0.0, "reason": "insufficient_coherent_structure"}, None
    guide, signal["smoothed_samples"] = _regional_guide(field, support)
    center = float(np.percentile(guide[support], _CENTER_PERCENTILE))
    signal["center"] = center
    offsets = np.zeros(evidence.shape, np.float32)
    offsets[:h, :w][support] = np.clip(center - guide[support], -1.0, 1.0)
    usable = np.zeros(evidence.shape, bool)
    usable[:h, :w] = support
    restored, _ = restore_depth_with_validity(offsets, usable, evidence.transform)
    return signal, np.clip(restored, -1.0, 1.0)
