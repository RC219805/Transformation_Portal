"""Behavior contracts for the surface-aware depth-only PBR recipe."""

import numpy as np
import pytest
from PIL import Image

from transformation_portal.lux_depth_v3.pbr import PBRConfig
from transformation_portal.lux_depth_v3.pbr_surface import generate_surface_pbr_maps

pytestmark = pytest.mark.unit

_NEUTRAL_NORMAL = (128, 128, 255)


def test_flat_depth_has_neutral_maps():
    depth = np.full((65, 97), 0.37, dtype=np.float32)

    normal, roughness, ao = generate_surface_pbr_maps(depth)

    assert np.all(normal == _NEUTRAL_NORMAL)
    assert np.all(roughness == 128)
    assert np.all(ao == 255)


@pytest.mark.parametrize("transpose", [False, True])
def test_separated_flat_surfaces_do_not_acquire_detail_at_the_silhouette(transpose):
    depth = np.full((129, 193), 0.2, dtype=np.float32)
    depth[:, 96:] = 0.85
    if transpose:
        depth = depth.T

    normal, roughness, ao = generate_surface_pbr_maps(depth)

    assert np.all(normal == _NEUTRAL_NORMAL)
    assert np.all(roughness == 128)
    assert np.all(ao == 255)


def test_bilinear_upsampling_does_not_turn_a_depth_step_into_a_sloped_surface():
    depth = np.full((96, 128), 0.2, dtype=np.float32)
    depth[:, 64:] = 0.85
    resized = np.asarray(Image.fromarray(depth).resize((512, 384), Image.Resampling.BILINEAR))

    normal, roughness, ao = generate_surface_pbr_maps(resized)

    assert np.all(normal == _NEUTRAL_NORMAL)
    assert np.all(roughness == 128)
    assert np.all(ao == 255)


def test_planar_slope_stays_visible_at_different_output_resolutions():
    center_normals = []
    for height, width in [(128, 192), (384, 576)]:
        y, x = np.indices((height, width), dtype=np.float32)
        depth = 0.4 + 0.18 * x / width - 0.12 * y / width

        normal, roughness, ao = generate_surface_pbr_maps(depth)
        center = normal[height // 2, width // 2].astype(np.int16)
        center_normals.append(center)

        # Upward x slope and downward y slope retain the V3 RGB orientation.
        assert center[0] >= 130
        assert center[1] <= 126
        assert np.all(roughness == 128)
        assert np.all(ao == 255)

    np.testing.assert_allclose(center_normals[0], center_normals[1], atol=1, rtol=0)


@pytest.fixture
def smooth_recess():
    y, x = np.indices((151, 201), dtype=np.float32)
    radius_squared = ((x - 100) / 15) ** 2 + ((y - 75) / 15) ** 2
    return 0.45 + 0.18 * np.exp(-0.5 * radius_squared)


def test_ao_distinguishes_a_smooth_recess_from_a_convex_surface(smooth_recess):
    _, roughness, recess_ao = generate_surface_pbr_maps(smooth_recess)
    _, _, convex_ao = generate_surface_pbr_maps(0.9 - smooth_recess)
    center = np.s_[73:78, 98:103]

    assert 192 <= np.median(recess_ao[center]) < 255
    assert np.all(convex_ao[center] == 255)
    assert np.median(roughness[center]) >= 128
    assert roughness[0, 0] == 128
    assert recess_ao[0, 0] == 255


def test_zero_strengths_neutralize_normals_and_ao_and_keep_roughness_override(smooth_recess):
    config = PBRConfig(normal_strength=0, roughness_strength=0, ao_strength=0)

    normal, roughness, ao = generate_surface_pbr_maps(smooth_recess, config)

    assert np.all(normal == _NEUTRAL_NORMAL)
    assert np.all(roughness == 0)
    assert np.all(ao == 255)


@pytest.mark.parametrize("shape", [(1, 1), (1, 17), (17, 1), (11, 17)])
def test_surface_maps_preserve_small_non_square_shapes_and_byte_encoding(shape):
    depth = np.linspace(0.25, 0.75, num=shape[0] * shape[1], dtype=np.float32).reshape(shape)

    normal, roughness, ao = generate_surface_pbr_maps(depth)

    assert normal.shape == (*shape, 3)
    assert roughness.shape == ao.shape == shape
    assert normal.dtype == roughness.dtype == ao.dtype == np.uint8


def test_feature_touching_one_frame_edge_does_not_wrap_to_the_other_edge():
    x = np.arange(193, dtype=np.float32)
    transition = np.minimum(x / 64, 1)
    # Smoothly flatten to constant depth well before reaching the opposite edge.
    depth_profile = 0.3 + 0.025 * (1 - 3 * transition**2 + 2 * transition**3)
    depth = np.broadcast_to(depth_profile, (65, x.size))

    normal, roughness, ao = generate_surface_pbr_maps(depth)

    assert np.any(normal[:, :12] != _NEUTRAL_NORMAL)
    assert np.all(normal[:, -12:] == _NEUTRAL_NORMAL)
    assert np.all(roughness[:, -12:] == 128)
    assert np.all(ao[:, -12:] == 255)
