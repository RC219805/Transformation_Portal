"""Bounded depth alignment and photographic response for LuxDepthV5.

RGB may select between existing native surface depths only when a complete
native neighborhood supports two locally stable depth groups. Affine and
gradual ramps and ambiguous color matches retain the bilinear baseline. This
optional reconstruction does not prove physical discontinuities or recover
missing geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

import numpy as np

from transformation_portal.core.depth_evidence import DepthEvidence
from transformation_portal.core.image_artifact import (
    ImageMaster,
    ImageProxy,
    artifact_content_hash,
    freeze_metadata,
    immutable_array,
    metadata_payload,
    validate_source_sha256,
)
from transformation_portal.lux_depth_v4.photography import (
    linear_to_srgb,
    restore_depth,
    restore_depth_with_validity,
    srgb_to_linear,
)

_ALIGNMENT_SCHEMA = "tp.depth.aligned.v1"
_MIN_DEPTH_SPAN = 0.10
_MIN_COLOR_SEPARATION = 0.08
_MAX_COLOR_DISTANCE = 0.12
_MIN_COLOR_MARGIN = 0.03
_NATIVE_CLUSTER_TOLERANCE = 0.20
_MAX_CHUNK_PIXELS = 65536
DETAIL_REFINEMENT = "guided_bilinear_v5"
NOISE_AWARE_REFINEMENT = "guided_bilinear_v6"
REGIONAL_REFINEMENT = "guided_bilinear_v7"
STABLE_REFINEMENT = "guided_bilinear_v8"
_GUIDE_REFINEMENTS = frozenset({REGIONAL_REFINEMENT, STABLE_REFINEMENT})
DETAIL_REFINEMENTS = frozenset({DETAIL_REFINEMENT, NOISE_AWARE_REFINEMENT, *_GUIDE_REFINEMENTS})
_DETAIL_PERCENTILES = (1, 99)
_NOISE_FRACTION = 0.001
_FULL_RESPONSE_FRACTION = 0.05
_NOISE_ULPS = 8
# At a seventh of the axis a centered step crosses at most 2/5 of triplets.
_LAG_DIVISOR = 7
_MIN_SPATIAL_SAMPLES = 16
_MIN_SIDE_SAMPLES = 4
_SIDE_FRACTION = 0.25
# Gaussian p01-p99 span divided by median |X - 2Y + Z| for independent samples.
# 2 * Phi^-1(.99) / (sqrt(6) * Phi^-1(.75)).
_NOISE_SPAN_FACTOR = 2.816136323273464
_FULL_BELOW_RATIO = 0.5
_ABSTAIN_ABOVE_RATIO = 0.8
_MIN_BETWEEN_FRACTION = 0.2
_FULL_BETWEEN_FRACTION = 1 / 3
# Keep the mixed-signal averaging window local (about 3% of the short edge).
_EXPOSURE_RADIUS_DIVISOR = 64


def detail_policy(*, noise_aware: bool = False, regional: bool = False, stable: bool = False) -> dict[str, Any]:
    """Frozen experimental parameters for retained-source V6 plans and replay."""
    policy: dict[str, Any] = {
        "surface": {
            "method": "valid_native_bilinear_connected_soft_tails_v1",
            "percentiles": list(_DETAIL_PERCENTILES),
            "minimum_span_fraction": _FULL_RESPONSE_FRACTION,
            "minimum_edge_fraction": _MIN_DEPTH_SPAN,
        },
        "exposure": {
            "method": "native_spread_linear_ramp_v1",
            "noise_fraction": _NOISE_FRACTION,
            "noise_ulps": _NOISE_ULPS,
            "full_response_fraction": _FULL_RESPONSE_FRACTION,
        },
    }
    if stable:
        from .stable_exposure import stable_policy
        from .surface_continuity import surface_policy

        policy["surface"]["transition_guard"] = surface_policy()
        policy["regional_guard"] = stable_policy()
    elif regional:
        from .regional_exposure import regional_policy

        policy["surface"]["transition_guard"] = "monotone_native_footprint_v1"
        policy["regional_guard"] = regional_policy()
    elif noise_aware:
        policy["spatial_guard"] = {
            "method": "max_directional_median_second_difference_v1",
            "lag_divisor": _LAG_DIVISOR,
            "minimum_spatial_samples": _MIN_SPATIAL_SAMPLES,
            "minimum_side_samples": _MIN_SIDE_SAMPLES,
            "side_fraction": _SIDE_FRACTION,
            "noise_span_factor": _NOISE_SPAN_FACTOR,
            "full_below_ratio": _FULL_BELOW_RATIO,
            "abstain_above_ratio": _ABSTAIN_ABOVE_RATIO,
            "minimum_quadrant_variance_fraction": _MIN_BETWEEN_FRACTION,
            "full_quadrant_variance_fraction": _FULL_BETWEEN_FRACTION,
            "exposure_radius_divisor": _EXPOSURE_RADIUS_DIVISOR,
        }
    return policy


def _native_noise_span(evidence: DepthEvidence) -> float | None:
    """Estimate stochastic spread without smoothing the surface used for depth.

    Symmetric second differences cancel planar slopes. Sparse boundaries
    contribute little to the median. A longer lag also samples correlated
    noise that appears smooth at one pixel. Never use padding or invalid data.
    """
    h, w = evidence.transform.resized_shape
    field = evidence.native_depth[:h, :w]
    valid = evidence.valid_mask[:h, :w]
    estimates = []
    for values, mask in ((field, valid), (field.T, valid.T)):
        long_lag = max(1, values.shape[0] // _LAG_DIVISOR)
        for lag in ((1, long_lag) if long_lag > 1 else (1,)):
            supported = mask[: -2 * lag] & mask[lag:-lag] & mask[2 * lag :]
            if np.count_nonzero(supported) < _MIN_SPATIAL_SAMPLES:
                continue
            # Widen before subtracting, even for isolated float32 extremes.
            delta = values[: -2 * lag][supported].astype(np.float64)
            delta -= 2.0 * values[lag:-lag][supported].astype(np.float64)
            delta += values[2 * lag :][supported]
            estimates.append(float(np.median(np.abs(delta), overwrite_input=True)))
    return max(estimates) * _NOISE_SPAN_FACTOR if estimates else None


def _quadrant_variance_fraction(evidence: DepthEvidence, low: float, high: float) -> float:
    """Fraction of variance explained by broad spatial differences, even in noisy scenes."""
    h, w = evidence.transform.resized_shape
    field = evidence.native_depth[:h, :w]
    valid = evidence.valid_mask[:h, :w]
    # Limit outlier leverage for this statistic only. Compute in float64 so
    # the variance stays finite even for extreme native depth magnitudes.
    values = np.clip(field.astype(np.float64), low, high)
    center = values[valid].mean()
    total = np.square(values[valid] - center).sum()
    if not total:
        return 0.0
    between = 0.0
    for rows in (slice(None, h // 2), slice(h // 2, None)):
        for cols in (slice(None, w // 2), slice(w // 2, None)):
            group = values[rows, cols][valid[rows, cols]]
            if group.size >= _MIN_SPATIAL_SAMPLES:
                between += group.size * (float(group.mean()) - center) ** 2
    return min(1.0, float(between / total))


@dataclass(frozen=True)
class _DetailRange:
    """Fit only positive, in-frame, known non-sky native samples."""

    minimum: float
    low: float
    high: float
    maximum: float

    @classmethod
    def fit(cls, evidence: DepthEvidence) -> _DetailRange:
        return cls.from_samples(evidence.native_depth[evidence.valid_mask])

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> _DetailRange:
        low, high = np.percentile(samples.astype(np.float64), _DETAIL_PERCENTILES)
        return cls(float(samples.min()), float(low), float(high), float(samples.max()))

    @property
    def scale(self) -> float:
        return max(self.high - self.low, self.high * _FULL_RESPONSE_FRACTION)

    @property
    def interpolation_unit(self) -> float:
        # Leave headroom for float32 weighted interpolation even with a
        # subnormal main surface and an isolated float32-maximum sample.
        return max(self.scale, 2.0 * self.maximum / float(np.finfo(np.float32).max))

    def surface(self, evidence: DepthEvidence) -> np.ndarray:
        # An affine change of units commutes with valid-weighted bilinear
        # interpolation. Centering also keeps a flat plane exactly flat at holes.
        valid = evidence.valid_mask
        result = np.zeros(evidence.shape, dtype=np.float32)
        samples = evidence.native_depth[valid].astype(np.float64)
        result[valid] = (samples - self.low) / self.interpolation_unit
        return result

    def _compress(self, values: np.ndarray) -> np.ndarray:
        # Keep the central range linear. Each tail approaches one extra span
        # continuously so a single extreme cannot flatten the main surfaces.
        center = np.clip(values, 0.0, self.high - self.low)
        tail = values - center
        return center + tail / (1.0 + np.abs(tail) / self.scale)

    def bound_surface(self, surface: np.ndarray, valid: np.ndarray) -> None:
        """Bound only after restoration and selection. Keep invalid zeros exact."""
        start, end = self._compress(np.array([self.minimum - self.low, self.maximum - self.low]))
        width = max(end - start, self.scale)
        # Float64 prevents overflow across the positive float32 domain. Limit
        # intermediate arrays to one tile even for full-resolution masters.
        flat, mask = surface.reshape(-1), valid.reshape(-1)
        for offset in range(0, flat.size, _MAX_CHUNK_PIXELS):
            tile = flat[offset : offset + _MAX_CHUNK_PIXELS]
            usable = mask[offset : offset + _MAX_CHUNK_PIXELS]
            values = self._compress(tile[usable].astype(np.float64) * self.interpolation_unit)
            tile[usable] = np.clip((values - start) / width, 0.0, 1.0)

    def response(self) -> dict[str, Any]:
        # Use spacing toward zero to stay finite even at float32 maximum.
        with np.errstate(under="ignore"):
            magnitude = np.float32(self.high)
            spacing = float(magnitude - np.nextafter(magnitude, np.float32(0)))
        floor = max(_NOISE_ULPS * spacing, _NOISE_FRACTION * self.high)
        span = self.high - self.low
        full = max(_FULL_RESPONSE_FRACTION * self.high, 2 * floor)
        weight = min(1.0, max(0.0, (span - floor) / (full - floor)))
        return {
            "p01": self.low,
            "p99": self.high,
            "noise_floor": floor,
            "full_response_span": full,
            "weight": weight,
            "reason": "insufficient_native_spread" if not weight else None,
        }

    def noise_aware_response(self, evidence: DepthEvidence) -> dict[str, Any]:
        """Attenuate only exposure, keeping the existing native-spread ceiling."""
        signal = self.response()
        signal.update(spread_weight=signal["weight"], noise_span=None, spatial_weight=0.0, smoothing_weight=0.0)
        if not signal["weight"]:
            return signal
        span = self.high - self.low
        samples = evidence.native_depth[evidence.valid_mask].astype(np.float64)
        low_count = np.count_nonzero(samples <= self.low + _SIDE_FRACTION * span)
        high_count = np.count_nonzero(samples >= self.high - _SIDE_FRACTION * span)
        if min(low_count, high_count) < _MIN_SIDE_SAMPLES:
            return {**signal, "weight": 0.0, "reason": "insufficient_surface_support"}
        noise = _native_noise_span(evidence)
        if noise is None:
            return {**signal, "weight": 0.0, "reason": "insufficient_spatial_support"}
        ratio = noise / span
        ramp = (_ABSTAIN_ABOVE_RATIO - ratio) / (_ABSTAIN_ABOVE_RATIO - _FULL_BELOW_RATIO)
        detail = min(1.0, max(0.0, ramp))
        # A low local signal-to-noise ratio can coexist with a real slope
        # or transition. Retain only a smoothed exposure guide in that case.
        spatial = detail
        if detail < 1.0:
            fraction = _quadrant_variance_fraction(evidence, self.low, self.high)
            signal["quadrant_variance_fraction"] = fraction
            broad = (fraction - _MIN_BETWEEN_FRACTION) / (_FULL_BETWEEN_FRACTION - _MIN_BETWEEN_FRACTION)
            spatial = max(detail, min(1.0, broad))
        return {
            **signal,
            "noise_span": noise,
            "smoothing_weight": 1.0 - detail if spatial else 0.0,
            "spatial_weight": spatial,
            "weight": signal["weight"] * spatial,
            "reason": "noise_dominated" if not spatial else None,
        }


def _regional_response(evidence: DepthEvidence) -> tuple[dict[str, Any], np.ndarray | None]:
    """Fit the exposure scale without using geometric extrema or invalid islands."""
    from .regional_exposure import regional_offsets, supported_samples

    selected = supported_samples(evidence)
    if selected is None:
        return {"weight": 0.0, "reason": "insufficient_connected_support"}, None
    support, samples = selected
    detail = _DetailRange.from_samples(samples)
    signal = detail.response()
    signal["connected_samples"] = int(support.sum())
    if not signal["weight"]:
        return signal, None
    field = np.zeros(support.shape, np.float32)
    field[support] = (samples.astype(np.float64) - detail.low) / detail.interpolation_unit
    detail.bound_surface(field, support)
    return regional_offsets(evidence, field, support, signal)


@dataclass(frozen=True)
class AlignedDepth:
    """Immutable master-grid derivatives; support score is not error probability."""

    relative_depth: np.ndarray
    valid_mask: np.ndarray
    support_mask: np.ndarray
    support_confidence: np.ndarray
    source_sha256: str
    evidence_content_hash: str
    master_content_hash: str
    metric_map_m: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    exposure_offset: np.ndarray | None = None

    def __post_init__(self) -> None:
        for digest in (self.source_sha256, self.evidence_content_hash, self.master_content_hash):
            validate_source_sha256(digest)
        relative = np.asarray(self.relative_depth)
        if relative.dtype != np.float32 or relative.ndim != 2 or min(relative.shape) <= 0:
            raise ValueError("Aligned relative depth must be nonempty float32 HW")
        for name in ("valid_mask", "support_mask"):
            mask = np.asarray(getattr(self, name))
            if mask.dtype != np.bool_ or mask.shape != relative.shape:
                raise ValueError("Aligned validity and support must be matching boolean rasters")
            object.__setattr__(self, name, immutable_array(mask, np.bool_))
        if np.any(self.valid_mask & ~self.support_mask):
            raise ValueError("Aligned usable samples cannot lie outside image support")
        for name in ("relative_depth", "support_confidence"):
            values = np.asarray(getattr(self, name))
            if values.dtype != np.float32 or values.shape != relative.shape or not np.isfinite(values).all():
                raise ValueError("Aligned derivatives require matching finite float32 rasters")
            if np.any((values < 0) | (values > 1)) or np.any(values[~self.valid_mask] != 0):
                raise ValueError("Aligned relative/support values must be bounded with zero invalid sentinels")
            object.__setattr__(self, name, immutable_array(values, np.float32))
        if self.metric_map_m is not None:
            metric = np.asarray(self.metric_map_m)
            if (
                metric.dtype != np.float32
                or metric.shape != relative.shape
                or not np.isfinite(metric).all()
                or np.any(metric[self.valid_mask] <= 0)
                or np.any(metric[~self.valid_mask] != 0)
            ):
                raise ValueError("Aligned metric depth requires positive valid values and zero invalid sentinels")
            object.__setattr__(self, "metric_map_m", immutable_array(metric, np.float32))
        if not isinstance(self.metadata, Mapping):
            raise ValueError("Aligned metadata must be a mapping")
        if self.exposure_offset is not None:
            offset = np.asarray(self.exposure_offset)
            if (
                self.metadata.get("refinement") not in _GUIDE_REFINEMENTS
                or offset.dtype != np.float32
                or offset.shape != relative.shape
                or not np.isfinite(offset).all()
                or np.any(np.abs(offset) > 1)
                or np.any(offset[~self.valid_mask] != 0)
            ):
                raise ValueError("Regional exposure requires bounded offsets on usable surfaces")
            object.__setattr__(self, "exposure_offset", immutable_array(offset, np.float32))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    @property
    def shape(self) -> tuple[int, int]:
        return self.relative_depth.shape

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": _ALIGNMENT_SCHEMA,
            "shape": list(self.shape),
            "source_sha256": self.source_sha256,
            "evidence_content_hash": self.evidence_content_hash,
            "master_content_hash": self.master_content_hash,
            "relative_semantics": "near_0_far_1",
            "has_metric_depth": self.metric_map_m is not None,
            "support_score_semantics": "interpolation_valid_support_fraction_not_accuracy_probability",
            "usable_pixels": int(self.valid_mask.sum()),
            "invalid_value": 0,
            "metadata": metadata_payload(self.metadata),
        }

    def content_hash(self) -> str:
        return artifact_content_hash(
            self.to_payload(),
            {
                "relative_depth": self.relative_depth,
                "valid_mask": self.valid_mask,
                "support_mask": self.support_mask,
                "support_confidence": self.support_confidence,
                "metric_map_m": self.metric_map_m,
                **({"exposure_offset": self.exposure_offset} if self.exposure_offset is not None else {}),
            },
        )


def _native_discontinuity_support(
    evidence: DepthEvidence, y0: np.ndarray, x0: np.ndarray, *, require_persistent_groups: bool = False
) -> np.ndarray:
    """Require two stable groups in a complete 4x4 native neighborhood.

    A 2x2 footprint cannot distinguish a one-dimensional affine slope from two
    surfaces. The legacy recipe checks group membership only. The v3 recipe
    additionally requires each group to have four samples, including two outside
    the central footprint. This rejects isolated native outliers without claiming
    that RGB agreement establishes a physical surface. Use raw float64 values so
    clipped percentile derivatives cannot disguise slopes or overflow the range.
    """
    height, width = evidence.transform.resized_shape
    usable = evidence.valid_mask
    native = evidence.native_depth
    central = np.stack(
        [
            native[np.clip(y0 + dy, 0, height - 1), np.clip(x0 + dx, 0, width - 1)]
            for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
    )
    central = np.where(np.isfinite(central), central, 0).astype(np.float64)
    low, high = central.min(axis=0), central.max(axis=0)
    tolerance = (high - low) * _NATIVE_CLUSTER_TOLERANCE
    supported = (y0 >= 1) & (y0 + 2 < height) & (x0 >= 1) & (x0 + 2 < width) & (high > low)
    group_counts = np.zeros((2, *supported.shape), dtype=np.uint8) if require_persistent_groups else None
    outer_counts = np.zeros_like(group_counts) if group_counts is not None else None
    for dy in (-1, 0, 1, 2):
        y = np.clip(y0 + dy, 0, height - 1)
        for dx in (-1, 0, 1, 2):
            x = np.clip(x0 + dx, 0, width - 1)
            values = native[y, x].astype(np.float64)
            supported &= usable[y, x]
            lower = np.abs(values - low) <= tolerance
            upper = np.abs(values - high) <= tolerance
            supported &= lower | upper
            if group_counts is not None and outer_counts is not None:
                group_counts[0] += lower
                group_counts[1] += upper
                if dy in (-1, 2) or dx in (-1, 2):
                    outer_counts[0] += lower
                    outer_counts[1] += upper
    if group_counts is not None and outer_counts is not None:
        supported &= (group_counts >= 4).all(axis=0) & (outer_counts >= 2).all(axis=0)
    return supported


def _count_native_bits(values: np.ndarray) -> np.ndarray:
    """Count the occupied cells of an unsigned 16-bit native neighborhood."""
    values = values - ((values >> 1) & np.uint16(0x5555))
    values = (values & np.uint16(0x3333)) + ((values >> 2) & np.uint16(0x3333))
    values = (values + (values >> 4)) & np.uint16(0x0F0F)
    return (values + (values >> 8)) & np.uint16(0x001F)


def _connected_native_discontinuity_support(evidence: DepthEvidence, y0: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """Require persistent four-connected support for every selectable sample.

    Counts alone allow separated native outliers to masquerade as a persistent
    surface. Each central sample must belong to a same-depth component with at
    least four cells, including two outside the central footprint. The component
    is confined to the complete 4x4 neighborhood; it establishes local support,
    not physical surface accuracy. Sixteen-bit flood fills keep scratch bounded.
    """
    supported = _native_discontinuity_support(evidence, y0, x0, require_persistent_groups=True)
    if not supported.any():
        return supported
    # The preceding complete-neighborhood guard excludes the image boundary.
    # These unclamped indices therefore identify sixteen distinct native cells;
    # repeated edge samples can never inflate component or outer-ring counts.
    rows, columns = y0[supported], x0[supported]
    central = np.stack([evidence.native_depth[rows + dy, columns + dx] for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))])
    central = central.astype(np.float64)
    low, high = central.min(axis=0), central.max(axis=0)
    tolerance = (high - low) * _NATIVE_CLUSTER_TOLERANCE
    groups = np.zeros((2, len(rows)), dtype=np.uint16)
    for row in range(4):
        for column in range(4):
            samples = evidence.native_depth[rows + row - 1, columns + column - 1].astype(np.float64)
            bit = np.uint16(1 << (4 * row + column))
            groups[0] |= np.where(np.abs(samples - low) <= tolerance, bit, np.uint16(0))
            groups[1] |= np.where(np.abs(samples - high) <= tolerance, bit, np.uint16(0))
    connected = np.ones(len(rows), dtype=bool)
    # Bits 5, 6, 9 and 10 are the central 2x2 footprint. Do not connect
    # diagonals or wrap horizontal neighbors across the 4x4 row boundary.
    outer = np.uint16(0xF99F)
    for seed in (5, 6, 9, 10):
        bit = np.uint16(1 << seed)
        group = np.where((groups[0] & bit) != 0, groups[0], groups[1])
        component = np.full(len(rows), bit, dtype=np.uint16)
        for _ in range(15):
            neighbors = (
                ((component & np.uint16(0x7777)) << 1)
                | ((component & np.uint16(0xEEEE)) >> 1)
                | (component << 4)
                | (component >> 4)
            )
            expanded = component | (neighbors & group)
            if np.array_equal(expanded, component):
                break
            component = expanded
        connected &= (_count_native_bits(component) >= 4) & (_count_native_bits(component & outer) >= 2)
    supported[supported] = connected
    return supported


def _guidance_ranges(size: int, limit: int, native_size: int | None) -> Iterator[tuple[int, int]]:
    """Keep competing assignments in the same tile when guarding transitions."""
    if native_size is None:
        for start in range(0, size, limit):
            yield start, min(start + limit, size)
        return
    # Cut at the first master center on or after a native center. An edge
    # footprint that cannot fit the scratch budget must stay bilinear.
    step = limit * native_size // size
    if not step:
        return
    start = 0
    for center in range(0, native_size, step):
        stop = ((2 * center + 1) * size + native_size - 1) // (2 * native_size)
        if stop > start:
            yield start, stop
        start = stop
    if start < size:
        yield start, size


def _guard_surface_transitions(
    accepted: np.ndarray,
    selected: np.ndarray,
    bilinear: np.ndarray,
    lower: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
) -> None:
    """Veto a footprint if the proposed depth reverses either native edge.

    RGB may move a supported transition within the interval between native
    centers. It cannot add another one. Include ambiguous bilinear pixels in
    the check and reject the whole footprint so the fallback stays monotone.
    """
    proposed = np.where(accepted, selected, bilinear)
    conflict = np.zeros_like(accepted)
    for axis, corners, index in ((1, (0, 1, 2, 3), x0), (0, (0, 2, 1, 3), y0)):
        a, b, c, d = corners
        rising = (lower[a] & ~lower[b]) | (lower[c] & ~lower[d])
        falling = (~lower[a] & lower[b]) | (~lower[c] & lower[d])
        # Four individually supported corners can still form a saddle.
        conflict |= rising & falling
        delta = np.diff(proposed, axis=axis)
        same = np.diff(index, axis=axis) == 0
        left = np.s_[:, :-1] if axis == 1 else np.s_[:-1, :]
        conflict[left] |= same & (((delta > 0) & ~rising[left]) | ((delta < 0) & ~falling[left]))
    if conflict.any():
        # Cache the veto only on the tile's native grid, shared by both
        # calibrated and relative output selections.
        rows, cols = y0 - y0[0, 0], x0 - x0[0, 0]
        veto = np.zeros((rows[-1, 0] + 1, cols[0, -1] + 1), bool)
        y, x = np.nonzero(conflict)
        veto[rows[y, 0], cols[0, x]] = True
        accepted &= ~veto[rows, cols]


def _surface_groups(
    samples: np.ndarray, minimum_span: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use identical two-surface classes on the native grid and master tiles."""
    low, high = samples.min(axis=0), samples.max(axis=0)
    span = high - low
    lower = samples <= low + span * 0.20
    upper = samples >= high - span * 0.20
    return low, span, lower, upper, (span >= minimum_span) & (lower | upper).all(axis=0)


def _native_order(evidence: DepthEvidence, native: np.ndarray, minimum_span: float, topology: np.ndarray) -> np.ndarray:
    """Cache connected classes for V8 before processing independent master tiles."""
    from .surface_continuity import native_run_order

    height, width = topology.shape
    lower = np.zeros((4, height, width), dtype=bool)
    valid = evidence.valid_mask
    topology.fill(0)
    for base in range(0, topology.size, _MAX_CHUNK_PIXELS):
        y, x = np.divmod(np.arange(base, min(base + _MAX_CHUNK_PIXELS, topology.size)), width)
        interior = (y >= 1) & (y + 2 < height) & (x >= 1) & (x + 2 < width)
        y, x = y[interior], x[interior]
        available = valid[y, x] & valid[y, x + 1] & valid[y + 1, x] & valid[y + 1, x + 1]
        y, x = y[available], x[available]
        samples = np.stack((native[y, x], native[y, x + 1], native[y + 1, x], native[y + 1, x + 1]))
        _, _, near, _, edge = _surface_groups(samples, minimum_span)
        if not edge.any():
            continue
        rows, cols = y[edge], x[edge]
        supported = _connected_native_discontinuity_support(evidence, rows, cols)
        topology[rows, cols] = supported
        lower[:, rows, cols] = near[:, edge] & supported
    return native_run_order(lower, _MAX_CHUNK_PIXELS)


def _guided_selection(
    evidence: DepthEvidence,
    master: ImageMaster,
    proxy: ImageProxy,
    relative: np.ndarray,
    valid: np.ndarray,
    metric: np.ndarray | None,
    *,
    native: np.ndarray,
    bilinear: np.ndarray | None = None,
    require_persistent_groups: bool = False,
    require_connected_groups: bool = False,
    guard_transitions: bool = False,
    protect_continuity: bool = False,
    detail: _DetailRange | None = None,
) -> dict[str, Any]:
    """Select existing surface samples only at supported two-cluster boundaries.

    Scratch allocations are bounded by a 65,536-pixel tile, independent of the
    master dimensions. The output and photographic master are the only full-grid
    carriers owned by this operation.
    """
    minimum_span = _MIN_DEPTH_SPAN
    if detail is not None:
        native = native.astype(np.float64)
        minimum_span *= detail.scale / detail.interpolation_unit
    source_valid = evidence.valid_mask
    height, width = master.shape
    small_height, small_width = proxy.transform.resized_shape
    # Cache connected support once per native footprint. V8 needs complete
    # native runs before tiling. Earlier recipes populate the cache lazily.
    native_topology = np.full((small_height, small_width), -1, dtype=np.int8) if require_connected_groups else None
    refined = candidates = ambiguous = 0
    tile_width = min(width, _MAX_CHUNK_PIXELS)
    tile_height = max(1, _MAX_CHUNK_PIXELS // tile_width)
    halo = 0
    order = None
    if protect_continuity:
        from .surface_continuity import MASTER_HALO, SEAM_ROUNDS, guard_continuity

        if native_topology is None:
            raise ValueError("Continuity checks require connected native support")
        order = _native_order(evidence, native, minimum_span, native_topology)
        # Include a full neighbor per seam pass, plus one anchor. This
        # lets the core see the same locally rejected proposals at a seam
        # as an untiled run, even after earlier tiles wrote their output.
        halo = MASTER_HALO + SEAM_ROUNDS * max(
            (height + small_height - 1) // small_height, (width + small_width - 1) // small_width
        )
    complete_intervals = guard_transitions or protect_continuity
    if complete_intervals:
        tile_width = tile_height = max(0, int(np.sqrt(_MAX_CHUNK_PIXELS)) - 2 * halo)
    for row, end_row in _guidance_ranges(height, tile_height, small_height if complete_intervals else None):
        top, bottom = max(0, row - halo), min(height, end_row + halo)
        ys = np.clip((np.arange(top, bottom) + 0.5) * small_height / height - 0.5, 0, small_height - 1)
        y0 = np.floor(ys).astype(np.intp)[:, None]
        y1 = np.minimum(y0 + 1, small_height - 1)
        for col, end_col in _guidance_ranges(width, tile_width, small_width if complete_intervals else None):
            left, right = max(0, col - halo), min(width, end_col + halo)
            # Evaluate each proposal with its own native footprint, including
            # the neighboring sides of shared centers. Only the core counts
            # toward the receipt or updates the output arrays.
            core = np.s_[row - top : end_row - top, col - left : end_col - left]
            xs = np.clip((np.arange(left, right) + 0.5) * small_width / width - 0.5, 0, small_width - 1)
            x0 = np.floor(xs).astype(np.intp)[None, :]
            x1 = np.minimum(x0 + 1, small_width - 1)
            indices = ((y0, x0), (y0, x1), (y1, x0), (y1, x1))
            samples = np.stack([native[y, x] for y, x in indices])
            available = np.stack([source_valid[y, x] for y, x in indices]).all(axis=0)
            low, span, lower, upper, edge = _surface_groups(samples, minimum_span)
            edge &= available & valid[top:bottom, left:right]
            if edge.any():
                if native_topology is None:
                    edge &= _native_discontinuity_support(
                        evidence, y0, x0, require_persistent_groups=require_persistent_groups
                    )
                elif order is not None:
                    edge &= native_topology[y0, x0] == 1
                else:
                    footprints = np.unique((y0 * small_width + x0)[edge])
                    rows, columns = np.divmod(footprints, small_width)
                    missing = native_topology[rows, columns] < 0
                    rows, columns = rows[missing], columns[missing]
                    if len(rows):
                        native_topology[rows, columns] = _connected_native_discontinuity_support(evidence, rows, columns)
                    edge &= native_topology[y0, x0] == 1
            count = int(edge[core].sum())
            candidates += count
            if not count:
                continue
            colors = np.stack([proxy.pixels[y, x].astype(np.float32) / 255 for y, x in indices])
            guide = np.clip(linear_to_srgb(master.pixels[top:bottom, left:right]), 0, 1)
            costs = np.sqrt(np.mean((colors - guide) ** 2, axis=3))
            lower_cost = np.where(lower, costs, np.inf)
            upper_cost = np.where(upper, costs, np.inf)
            best_lower = lower_cost.argmin(axis=0)
            best_upper = upper_cost.argmin(axis=0)
            min_lower, min_upper = lower_cost.min(axis=0), upper_cost.min(axis=0)
            chosen = np.where(min_lower <= min_upper, best_lower, best_upper)
            low_color = np.take_along_axis(colors, best_lower[None, ..., None], axis=0)[0]
            high_color = np.take_along_axis(colors, best_upper[None, ..., None], axis=0)[0]
            separation = np.sqrt(np.mean((low_color - high_color) ** 2, axis=2))
            accepted = (
                edge
                & (separation >= _MIN_COLOR_SEPARATION)
                & (np.minimum(min_lower, min_upper) <= _MAX_COLOR_DISTANCE)
                & (np.abs(min_lower - min_upper) >= _MIN_COLOR_MARGIN)
            )
            selected = np.take_along_axis(samples, chosen[None], axis=0)[0]
            destination = relative[top:bottom, left:right]
            if guard_transitions and accepted.any():
                _guard_surface_transitions(accepted, selected, destination, lower, y0, x0)
            if protect_continuity and accepted.any():
                if bilinear is None:
                    raise ValueError("Continuity checks require immutable interpolation")
                guard_continuity(
                    accepted,
                    selected,
                    bilinear[top:bottom, left:right],
                    lower,
                    low + span * 0.5,
                    y0,
                    x0,
                    guide,
                    (low_color, high_color),
                    order[y0, x0] if order is not None else None,
                )
            accepted, selected, destination = accepted[core], selected[core], destination[core]
            refined += int(np.count_nonzero(accepted & (destination != selected)))
            ambiguous += int(np.count_nonzero(edge[core] & ~accepted))
            np.copyto(destination, selected, where=accepted)
            if metric is not None:
                assert evidence.metric_map_m is not None
                metric_samples = np.stack([evidence.metric_map_m[y, x] for y, x in indices])
                selected_metric = np.take_along_axis(metric_samples, chosen[None], axis=0)[0]
                np.copyto(metric[row:end_row, col:end_col], selected_metric[core], where=accepted)
    receipt = {
        "candidate_pixels": candidates,
        "refined_pixels": refined,
        "ambiguous_pixels": ambiguous,
        "min_native_relative_span": _MIN_DEPTH_SPAN,
        "native_support": "complete_4x4_two_stable_depth_groups",
        "max_native_group_deviation_fraction": _NATIVE_CLUSTER_TOLERANCE,
        "min_rgb_separation": _MIN_COLOR_SEPARATION,
        "max_rgb_match_distance": _MAX_COLOR_DISTANCE,
        "min_rgb_match_margin": _MIN_COLOR_MARGIN,
        "max_scratch_tile_pixels": _MAX_CHUNK_PIXELS,
        "fallback": "valid_weighted_bilinear",
        "quality_acceptance": "unestablished",
    }
    if require_persistent_groups:
        receipt["native_support"] = "complete_4x4_persistent_two_depth_groups"
        receipt["minimum_native_samples_per_group"] = 4
        receipt["minimum_outer_samples_per_group"] = 2
    if require_connected_groups:
        receipt["native_support"] = "complete_4x4_connected_two_depth_groups"
        receipt["native_connectivity"] = "four_connected_per_central_sample"
        receipt["minimum_native_samples_per_component"] = 4
        receipt["minimum_outer_samples_per_component"] = 2
    if detail is not None:
        del receipt["min_native_relative_span"]
        receipt["min_native_depth_span"] = _MIN_DEPTH_SPAN * detail.scale
    return receipt


def align_depth(
    evidence: DepthEvidence,
    master: ImageMaster,
    proxy: ImageProxy,
    *,
    refinement: str = "guided_bilinear",
) -> AlignedDepth:
    """Reconstruct master-grid derivatives without changing native evidence.

    ``guided_bilinear`` preserves the legacy V5 evidence recipe. The explicit
    ``guided_bilinear_v3`` derivative requires persistent native groups and is
    available to successor consumers. ``guided_bilinear_v4`` additionally
    requires connected support for every selectable native sample. Neither
    successor derivative reinterprets existing plans. Opt-in v5 selects on
    unclipped native values and bounds the result only on the master grid.
    V6 uses the same geometry with a separate spatial exposure safeguard.
    V7 checks proposed transitions and derives an independent exposure guide.
    V8 adds continuity across native cells and a spatially supported guide.
    """
    if not isinstance(evidence, DepthEvidence) or not isinstance(master, ImageMaster) or not isinstance(proxy, ImageProxy):
        raise ValueError("Alignment requires typed depth, master, and proxy evidence")
    if refinement not in {"guided_bilinear", "guided_bilinear_v3", "guided_bilinear_v4", *DETAIL_REFINEMENTS, "bilinear"}:
        raise ValueError("Unsupported depth refinement recipe")
    master_hash = master.content_hash()
    if (
        evidence.source_sha256 != master.source_sha256
        or evidence.transform != proxy.transform
        or proxy.transform.original_shape != master.shape
        or proxy.master_content_hash != master_hash
        or evidence.metadata.get("proxy_master_content_hash") != master_hash
        or evidence.metadata.get("proxy_content_hash")
        != artifact_content_hash(
            {"transform": proxy.transform.to_payload(), "master_content_hash": proxy.master_content_hash},
            {"pixels": proxy.pixels},
        )
    ):
        raise ValueError("Depth alignment inputs do not bind the same source, master, and geometry")
    preserve_detail = refinement in DETAIL_REFINEMENTS
    stable = refinement == STABLE_REFINEMENT
    surface = evidence
    if stable:
        from .surface_continuity import supported_surface

        surface = supported_surface(evidence, proxy)
    detail = _DetailRange.fit(surface) if preserve_detail and evidence.valid_mask.any() else None
    native = detail.surface(surface) if detail is not None else evidence.relative_depth()
    relative, valid = restore_depth_with_validity(native, evidence.valid_mask, proxy.transform)
    # Pillow-backed bilinear output can be a read-only NumPy view.
    bilinear = relative if stable else None
    relative = relative.copy()
    metric = None
    if surface.metric_map_m is not None:
        metric, metric_valid = restore_depth_with_validity(surface.metric_map_m, evidence.valid_mask, proxy.transform)
        metric = metric.copy()
        if not np.array_equal(metric_valid, valid):
            raise ValueError("Metric and relative alignment support disagree")
    if refinement != "bilinear" and valid.any():
        recipe = _guided_selection(
            surface,
            master,
            proxy,
            relative,
            valid,
            metric,
            native=native,
            bilinear=bilinear,
            require_persistent_groups=refinement != "guided_bilinear",
            require_connected_groups=refinement == "guided_bilinear_v4" or preserve_detail,
            guard_transitions=refinement == REGIONAL_REFINEMENT,
            protect_continuity=stable,
            detail=detail,
        )
    else:
        recipe = {"candidate_pixels": 0, "refined_pixels": 0, "ambiguous_pixels": 0}
    # Reuse the original interpolation lifetime for the support map.
    del bilinear
    support_score = restore_depth(evidence.valid_mask.astype(np.float32), proxy.transform)
    support_score = np.where(valid, np.clip(support_score, 0, 1), 0).astype(np.float32)
    exposure_offset = None
    if preserve_detail:
        noise_aware = refinement == NOISE_AWARE_REFINEMENT
        regional = refinement == REGIONAL_REFINEMENT
        if detail is not None:
            detail.bound_surface(relative, valid)
            if stable:
                from .stable_exposure import stable_response

                recipe["corrected_native_sites"] = (
                    int(np.count_nonzero((surface.native_depth != evidence.native_depth) & evidence.valid_mask))
                    if surface is not evidence
                    else 0
                )
                recipe["native_signal"], exposure_offset = stable_response(evidence)
            elif regional:
                recipe["native_signal"], exposure_offset = _regional_response(evidence)
            else:
                recipe["native_signal"] = detail.noise_aware_response(evidence) if noise_aware else detail.response()
        else:
            recipe["native_signal"] = {"weight": 0.0, "reason": "no_usable_surface"}
        recipe["policy"] = detail_policy(noise_aware=noise_aware, regional=regional, stable=stable)
    return AlignedDepth(
        relative_depth=relative,
        valid_mask=valid,
        support_mask=np.ones(master.shape, bool),
        support_confidence=support_score,
        source_sha256=master.source_sha256,
        evidence_content_hash=evidence.content_hash(),
        master_content_hash=master_hash,
        metric_map_m=metric,
        exposure_offset=exposure_offset,
        metadata={
            "recipe": {
                "guided_bilinear": "bounded_two_surface_rgb_selection_v2",
                "guided_bilinear_v3": "bounded_two_surface_rgb_selection_v3",
                "guided_bilinear_v4": "bounded_two_surface_rgb_selection_v4",
                DETAIL_REFINEMENT: "bounded_two_surface_rgb_selection_v5",
                NOISE_AWARE_REFINEMENT: "bounded_two_surface_rgb_selection_v5",
                REGIONAL_REFINEMENT: "bounded_two_surface_rgb_selection_v6",
                STABLE_REFINEMENT: "bounded_two_surface_rgb_selection_v7",
                "bilinear": "valid_bilinear_v1",
            }[refinement],
            "refinement": refinement,
            "geometry": proxy.transform.to_payload(),
            "native_preserved": True,
            **recipe,
        },
    )


def _exposure_guide(guide: np.ndarray, allowed: np.ndarray, blend: float) -> np.ndarray:
    """Smooth the photographic guide only, excluding unauthorized contributors."""
    from scipy.ndimage import uniform_filter

    radius = max(1, min(guide.shape) // _EXPOSURE_RADIUS_DIVISOR)
    size = 2 * radius + 1
    support = uniform_filter(allowed.astype(np.float32), size=size, mode="constant")
    smoothed = uniform_filter(np.where(allowed, guide, 0), size=size, mode="constant")
    np.divide(smoothed, support, out=smoothed, where=allowed & (support > 0))
    return guide + blend * (smoothed - guide)


def enhance_master_v5(
    master: ImageMaster,
    aligned: AlignedDepth,
    *,
    strength: float = 0.25,
    clarity: float = 0.0,
    protected_mask: np.ndarray | None = None,
) -> tuple[ImageMaster, dict[str, Any]]:
    """Apply bounded exposure/clarity only where surface use is authorized.

    Explicit protected regions, sky/invalid samples, and nonopaque pixels are
    copied exactly. Interpolation support attenuates the edit, never certifies
    depth correctness. Clarity adds at most 0.05 * clarity linear units/channel.
    """
    if not isinstance(master, ImageMaster) or not isinstance(aligned, AlignedDepth):
        raise ValueError("V5 enhancement requires typed photographic and aligned evidence")
    if (
        master.shape != aligned.shape
        or master.source_sha256 != aligned.source_sha256
        or master.content_hash() != aligned.master_content_hash
    ):
        raise ValueError("Aligned depth does not authorize this photographic master")
    if (
        isinstance(strength, bool)
        or isinstance(clarity, bool)
        or not np.isfinite([strength, clarity]).all()
        or not 0 <= strength <= 1
        or not 0 <= clarity <= 1
    ):
        raise ValueError("Photographic strength and clarity must be finite in [0,1]")
    allowed = aligned.valid_mask.copy()
    if protected_mask is not None:
        protected = np.asarray(protected_mask)
        if protected.dtype != np.bool_ or protected.shape != master.shape:
            raise ValueError("Protected regions must be a boolean mask on the master grid")
        allowed &= ~protected
    if master.alpha is not None:
        allowed &= master.alpha == 1
    smoothing = 0.0
    if aligned.metadata.get("refinement") in DETAIL_REFINEMENTS:
        signal = aligned.metadata.get("native_signal")
        if not isinstance(signal, Mapping):
            raise ValueError("Detail refinement requires a bounded native signal weight")
        signal_weight = signal.get("weight")
        if type(signal_weight) is not float or not 0 <= signal_weight <= 1:
            raise ValueError("Detail refinement requires a bounded native signal weight")
        strength *= signal_weight
        if aligned.metadata["refinement"] == NOISE_AWARE_REFINEMENT and strength:
            smoothing_weight = signal.get("smoothing_weight")
            if type(smoothing_weight) is not float or not 0 <= smoothing_weight <= 1:
                raise ValueError("Noise-aware exposure requires a bounded smoothing weight")
            smoothing = smoothing_weight
    pixels = master.pixels.copy()
    depth_applied = clarity_applied = False
    if allowed.any():
        guide = aligned.relative_depth
        if smoothing:
            guide = _exposure_guide(guide, allowed, smoothing)
        if strength and aligned.metadata.get("refinement") in _GUIDE_REFINEMENTS:
            if aligned.exposure_offset is None:
                raise ValueError("Missing regional exposure offsets")
            exposure = aligned.exposure_offset * float(strength) * aligned.support_confidence
            pixels *= np.where(allowed, np.exp2(exposure), 1.0)[..., None]
            depth_applied = bool(exposure[allowed].any())
        elif strength and np.ptp(guide[allowed]) > 1e-6:
            center = float(np.percentile(guide[allowed], 75))
            exposure = np.clip(center - guide, -1, 1) * float(strength) * aligned.support_confidence
            gain = np.where(allowed, np.exp2(exposure), 1.0)
            pixels *= gain[..., None]
            depth_applied = True
        if clarity:
            from scipy.ndimage import gaussian_filter

            encoded = linear_to_srgb(pixels)
            weight = gaussian_filter(allowed.astype(np.float32), sigma=1.0)
            smooth = gaussian_filter(np.where(allowed[..., None], encoded, 0), sigma=(1, 1, 0))
            smooth /= np.maximum(weight[..., None], 1e-6)
            candidate = srgb_to_linear(encoded + float(clarity) * 0.2 * (encoded - smooth))
            delta = np.clip(candidate - pixels, -0.05 * float(clarity), 0.05 * float(clarity))
            pixels += np.where(allowed[..., None], delta * aligned.support_confidence[..., None], 0)
            clarity_applied = True
    # Preserve protected samples bit-for-bit, including signed zero.
    pixels[~allowed] = master.pixels[~allowed]
    if not np.isfinite(pixels).all():
        raise ValueError("Photographic response exceeded finite float32 representation")
    changed = np.any(pixels != master.pixels, axis=2)
    report = {
        "schema": "tp.depth.response.v1",
        "depth_applied": depth_applied,
        "clarity_applied": clarity_applied,
        "strength": float(strength),
        "clarity": float(clarity),
        "max_exposure_stops": float(strength),
        "max_clarity_linear_delta": 0.05 * float(clarity),
        "authorized_pixels": int(allowed.sum()),
        "protected_pixels": int((~allowed).sum()),
        "changed_pixels": int(changed.sum()),
        "max_absolute_linear_delta": float(np.max(np.abs(pixels - master.pixels))),
        "aligned_content_hash": aligned.content_hash(),
        "quality_acceptance": "unestablished",
    }
    metadata = metadata_payload(master.metadata)
    metadata["finishing"] = {"version": "v5.0", **report}
    return (
        ImageMaster(pixels, master.source_sha256, master.source_bit_depth, master.alpha, metadata, master.source_icc),
        report,
    )


def generate_preview_maps_v5(evidence: DepthEvidence) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Produce explicitly nonphysical previews with complete valid filter support.

    Fixed derivative scales avoid letting an invalid hole alter global preview
    normalization. A map pixel is unknown unless its complete derivative and
    smoothing neighborhood lies on usable in-frame surface evidence.
    """
    from scipy import ndimage

    if not isinstance(evidence, DepthEvidence):
        raise ValueError("Preview maps require typed native depth evidence")
    values = evidence.relative_depth()
    usable = evidence.valid_mask
    normal_valid = ndimage.minimum_filter(usable, size=3, mode="constant", cval=0)
    roughness_valid = ndimage.minimum_filter(usable, size=9, mode="constant", cval=0)
    ao_valid = ndimage.minimum_filter(usable, size=13, mode="constant", cval=0)
    dx = ndimage.sobel(values, axis=1, mode="nearest") / 8.0
    dy = ndimage.sobel(values, axis=0, mode="nearest") / 8.0
    normals = np.stack((-dx, -dy, np.ones_like(values)), axis=2)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    normal = np.rint((normals + 1) * 127.5).astype(np.uint8)
    detail = np.abs(ndimage.laplace(values, mode="nearest"))
    roughness = np.rint(np.clip(ndimage.uniform_filter(detail, size=7, mode="nearest"), 0, 1) * 255).astype(np.uint8)
    occlusion = ndimage.uniform_filter(np.hypot(dx, dy), size=11, mode="nearest")
    ao = np.rint((1 - 0.5 * np.clip(occlusion, 0, 1)) * 255).astype(np.uint8)
    normal[~normal_valid] = [128, 128, 255]
    roughness[~roughness_valid] = 0
    ao[~ao_valid] = 255
    return {"normal": normal, "roughness": roughness, "ao": ao}, {
        "kind": "depth_derived_preview",
        "physical_material_estimate": False,
        "recipe": "valid_support_fixed_derivatives_v1",
        "depth_content_hash": evidence.content_hash(),
        "shape": list(evidence.shape),
        "support_policy": "complete_usable_surface_filter_neighborhood",
        "support_radius_pixels": {"normal": 1, "roughness": 4, "ao": 6},
        "valid_fraction": {
            "normal": float(normal_valid.mean()),
            "roughness": float(roughness_valid.mean()),
            "ao": float(ao_valid.mean()),
        },
        "invalid_values": {"normal": [128, 128, 255], "roughness": 0, "ao": 255},
    }
