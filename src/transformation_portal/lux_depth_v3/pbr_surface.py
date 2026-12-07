"""Conservative PBR previews from V3 relative scene depth."""

import numpy as np
from scipy import ndimage

from .pbr import PBRConfig

# Estimate slopes at a stable screen-space scale for native and resized depth.
_REFERENCE_WIDTH = 512
_DEPTH_RELIEF = 0.25
# Bound the slope represented by this screen-space estimate before applying strength.
_MAX_RELIEF_SLOPE = 0.65
# Large changes without matching continuation are depth discontinuities.
_DEPTH_JUMP = 0.02
_CONTINUATION_TOLERANCE = 0.0125
_CURVATURE_FLOOR = 0.0005
_CURVATURE_GAIN = 16.0
_ROUGHNESS_BASE = 0.5
_ROUGHNESS_DETAIL_RANGE = 0.125


def _axis_surface(depth: np.ndarray, axis: int, radius: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate slope, recession, support and discontinuity evidence for one axis."""
    values = np.moveaxis(depth, axis, -1)
    length = values.shape[-1]
    if length == 1:
        return np.zeros_like(depth), np.zeros_like(depth), np.ones(depth.shape, dtype=bool), np.zeros(depth.shape, dtype=bool)

    radius = min(radius, length - 1)
    difference = values[..., radius:] - values[..., :-radius]
    change = np.abs(difference)
    continuous = np.ones(difference.shape, dtype=bool)
    if difference.shape[-1] > radius:
        continuation = np.abs(difference[..., radius:] - difference[..., :-radius])
        consistent = continuation <= _CONTINUATION_TOLERANCE
        continuous[..., radius:] &= consistent
        continuous[..., :-radius] &= consistent
    else:
        # There are too few samples to establish continuation of a large change.
        continuous.fill(False)
    supported = (change <= _DEPTH_JUMP) | continuous

    forward = np.zeros_like(values)
    backward = np.zeros_like(values)
    forward[..., :-radius] = np.where(supported, difference, 0)
    backward[..., radius:] = forward[..., :-radius]
    support_forward = np.zeros(values.shape, dtype=bool)
    support_backward = np.zeros(values.shape, dtype=bool)
    support_forward[..., :-radius] = supported
    support_backward[..., radius:] = supported
    discontinuity = np.zeros(values.shape, dtype=bool)
    discontinuity[..., :-radius] = ~supported
    discontinuity[..., radius:] |= ~supported

    both = support_forward & support_backward
    slope = (forward + backward) / np.where(both, np.float32(2 * radius), np.float32(radius))
    # Relative depth increases away from the camera. A positive residual
    # indicates a local recession. One-sided support cannot establish curvature.
    recession = np.where(both, (backward - forward) * 0.5, 0)
    return (
        np.moveaxis(slope, -1, axis),
        np.moveaxis(recession, -1, axis),
        np.moveaxis(both, -1, axis),
        np.moveaxis(discontinuity, -1, axis),
    )


def _blur(values: np.ndarray, support: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Smooth only where the whole window has reliable same-surface support."""
    if radius <= 0:
        return values, support
    size = 2 * radius + 1
    trusted = ndimage.minimum_filter(support, size=size, mode="nearest")
    return ndimage.uniform_filter(values, size=size, mode="nearest"), trusted


def generate_surface_pbr_maps(depth: np.ndarray, config: PBRConfig = PBRConfig()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normal, roughness and AO previews as RGB, L and L uint8 arrays.

    Normals represent screen-space relief. Roughness is a mid-gray placeholder
    with bounded depth-detail variation. AO is a local concavity cue. Relative
    monocular depth alone cannot establish material reflectance or world geometry.
    """
    if depth.ndim != 2 or not depth.size:
        raise ValueError(f"Depth must be a nonempty 2D array, got shape {depth.shape}")
    if not np.isfinite(depth).all():
        raise ValueError("Depth contains NaN or Inf values")
    if config.roughness_strength < 0:
        raise ValueError("roughness_strength must be non-negative")
    if config.ao_strength < 0:
        raise ValueError("ao_strength must be non-negative")

    near, far = float(depth.min()), float(depth.max())
    if near == far:
        relative = np.zeros(depth.shape, dtype=np.float32)
    else:
        relative = ((depth.astype(np.float64) - near) / (far - near)).astype(np.float32)

    longest = max(relative.shape)
    radius = max(1, round(longest / _REFERENCE_WIDTH))
    dx, recess_x, support_x, jump_x = _axis_surface(relative, axis=1, radius=radius)
    dy, recess_y, support_y, jump_y = _axis_surface(relative, axis=0, radius=radius)
    # A resize can spread a step into several individually smooth samples.
    # Abstain around a detected step, including its interpolated transition.
    discontinuity = ndimage.maximum_filter(jump_x | jump_y, size=2 * radius + 1, mode="nearest")
    surface_support = support_x & support_y & ~discontinuity

    # Keep the established V3 RGB orientation while correcting for pixel scale.
    scale = np.float32(max(longest - 1, 1) * _DEPTH_RELIEF)
    for slope in (dx, dy):
        smoothed, trusted = _blur(slope, surface_support, config.normal_blur_radius)
        np.copyto(slope, smoothed, where=trusted)
        slope[discontinuity] = 0
        slope *= scale
    gain = np.float32(config.normal_strength * _MAX_RELIEF_SLOPE) / np.maximum(np.hypot(dx, dy), _MAX_RELIEF_SLOPE)
    dx *= gain
    dy *= gain
    length = np.sqrt(1.0 + dx**2 + dy**2)
    normals = np.stack((dx / length, dy / length, 1.0 / length), axis=-1)
    normal_map = np.rint((normals + 1.0) * 127.5).astype(np.uint8)

    detail = np.maximum(np.maximum(np.abs(recess_x), np.abs(recess_y)) - _CURVATURE_FLOOR, 0)
    detail, trusted = _blur(detail, surface_support, config.roughness_blur_radius)
    roughness = np.full(relative.shape, _ROUGHNESS_BASE, dtype=np.float32)
    if config.roughness_strength == 0:
        roughness.fill(0)
    else:
        response = np.clip(detail * _CURVATURE_GAIN * config.roughness_strength, 0, 1)
        roughness += np.where(trusted, response * _ROUGHNESS_DETAIL_RANGE, 0)

    # Only signed recesses contribute to AO. Fixed gain keeps isolated noise
    # from setting the contrast for a whole image.
    recession = np.maximum(recess_x + recess_y - _CURVATURE_FLOOR, 0)
    recession, trusted = _blur(recession, surface_support, config.ao_blur_radius)
    occlusion = np.where(trusted, np.clip(recession * _CURVATURE_GAIN * config.ao_strength, 0, 1), 0)
    ao = np.clip(1.0 - occlusion * (1.0 - config.ao_bias), 0, 1)
    return normal_map, np.rint(roughness * 255).astype(np.uint8), np.rint(ao * 255).astype(np.uint8)
