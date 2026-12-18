"""Separate the experimental exposure response from retained depth geometry."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tests.lux_depth_v5.test_pipeline import SessionFixture, execute
from transformation_portal.core.depth_evidence import build_depth_evidence
from transformation_portal.core.image_artifact import ImageMaster
from transformation_portal.lux_depth_v4.photography import create_proxy
from transformation_portal.lux_depth_v5.photography import enhance_master_v5
from transformation_portal.lux_depth_v6.depth_maps import DepthMapRecipe
from transformation_portal.lux_depth_v6.evidence import verify_execution_evidence
from transformation_portal.lux_depth_v6.pipeline import run
from transformation_portal.lux_depth_v6.plan import LuxDepthV6Request, prepare
from transformation_portal.lux_depth_v6.reconstruction import reconstruct_depth_baseline

pytestmark = pytest.mark.unit

_SIZE = 168
_REFERENCE = DepthMapRecipe("guided_bilinear_v5")
_CANDIDATE = DepthMapRecipe("guided_bilinear_v6")
_CONFIG = {"depth": {"precision": "fp32", "refinement": "guided_bilinear"}, "strength": 0.25, "clarity": 0.0}


def _scene(native, *, sky=None):
    master = ImageMaster(np.full((*native.shape, 3), 0.5, np.float32), "a" * 64, 32)
    proxy = create_proxy(master, max(native.shape))
    sky = np.zeros_like(native, bool) if sky is None else sky
    evidence = build_depth_evidence(native.astype(np.float32), sky, proxy, master.source_sha256)
    return master, evidence, proxy, _CONFIG


@pytest.mark.parametrize("seed", [13, 881, 1729])
@pytest.mark.parametrize("sigma", [0, 2, 4])
def test_gaussian_noise_preserves_geometry_without_amplifying_rgb(seed, sigma):
    noise = gaussian_filter(np.random.default_rng(seed).standard_normal((_SIZE, _SIZE)), sigma)
    scene = _scene(10 * (1 + 0.01 * noise / noise.std()))
    original, evidence = scene[:2]
    before = evidence.content_hash()
    reference, _, old, _ = reconstruct_depth_baseline(*scene, _REFERENCE)
    result, receipt, new, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert receipt["schema"] == "tp.lux.depth_reconstruction.v4"
    assert receipt["native_signal"]["spread_weight"] > 0
    assert receipt["native_signal"]["reason"] == "noise_dominated"
    assert reference.pixels.tobytes() != original.pixels.tobytes()
    assert result.pixels.tobytes() == original.pixels.tobytes()
    assert old.relative_depth.tobytes() == new.relative_depth.tobytes()
    assert old.valid_mask.tobytes() == new.valid_mask.tobytes()
    assert evidence.content_hash() == before


@pytest.mark.parametrize("fraction", [0.002, 0.01, 0.05, 0.5])
@pytest.mark.parametrize("kind", ["slope", "step", "rail"])
def test_coherent_depth_retains_reference_response(fraction, kind):
    y, x = np.indices((_SIZE, _SIZE))
    patterns = {"slope": (2 * x + y) / (3 * _SIZE), "step": x >= _SIZE // 2, "rail": (x < 69) | (x >= 77)}
    scene = _scene(10 * (1 + fraction * patterns[kind]))
    old, _, old_map, _ = reconstruct_depth_baseline(*scene, _REFERENCE)
    new, receipt, new_map, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert old.pixels.tobytes() != scene[0].pixels.tobytes()
    assert receipt["native_signal"]["spatial_weight"] == 1
    assert new.pixels.tobytes() == old.pixels.tobytes()
    assert old_map.relative_depth.tobytes() == new_map.relative_depth.tobytes()
    if kind == "rail":
        assert np.all(new_map.relative_depth[:, 69:77] < new_map.relative_depth[:, 80:81])


def test_mixed_step_keeps_contrast_while_reducing_within_surface_noise():
    noise = np.random.default_rng(41).standard_normal((_SIZE, _SIZE))
    step = np.where(np.arange(_SIZE) < _SIZE // 2, -1, 1)
    scene = _scene(10 * (1 + 0.01 * (step + noise)))
    reference, _, _, _ = reconstruct_depth_baseline(*scene, _REFERENCE)
    result, receipt, aligned, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert receipt["native_signal"]["smoothing_weight"] > 0
    old, new = reference.pixels[:, :, 0], result.pixels[:, :, 0]

    def contrast(pixels):
        return np.median(pixels[:, : _SIZE // 2]) - np.median(pixels[:, _SIZE // 2 :])

    assert contrast(new) >= 0.95 * contrast(old) > 0
    assert new[:, : _SIZE // 3].std() < old[:, : _SIZE // 3].std()
    protected = np.zeros_like(step, dtype=bool)
    protected[::2] = True
    protected = np.broadcast_to(protected, aligned.shape)
    result, _ = enhance_master_v5(scene[0], aligned, protected_mask=protected)
    assert result.pixels[protected].tobytes() == scene[0].pixels[protected].tobytes()
    corrupt = {**aligned.metadata["native_signal"], "smoothing_weight": 1.01}
    with pytest.raises(ValueError, match="smoothing weight"):
        enhance_master_v5(scene[0], replace(aligned, metadata={**aligned.metadata, "native_signal": corrupt}))


@pytest.mark.parametrize("length", [1, 100])
def test_isolated_outlier_cannot_enable_exposure_on_small_valid_island(length):
    field = np.ones((28, 28), np.float32)
    sky = np.ones_like(field, bool)
    sky[:10, :10] = False
    field[4, 4] = 1e30
    if length == 1:
        sky[:] = True
        sky[4, 4] = False
    scene = _scene(field, sky=sky)
    result, receipt, aligned, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert aligned.valid_mask.sum() == length
    assert receipt["depth_response"]["strength"] == 0
    assert result.pixels.tobytes() == scene[0].pixels.tobytes()


def test_disconnected_valid_samples_cannot_establish_spatial_support():
    y, x = np.indices((28, 28))
    sky = (x % 3 != 0) | (y % 3 != 0)
    scene = _scene(np.where(x < 14, 10, 20), sky=sky)
    result, receipt, _, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert receipt["native_signal"]["reason"] == "insufficient_spatial_support"
    assert result.pixels.tobytes() == scene[0].pixels.tobytes()


def test_masked_outliers_and_protected_pixels_are_excluded():
    y, x = np.indices((56, 56))
    field = np.where(x < 28, 10, 20).astype(np.float32)
    sky = y < 6
    field[sky] = np.nextafter(np.float32(np.inf), np.float32(0))
    field[12:15] = np.nan
    scene = _scene(field, sky=sky)
    _, receipt, aligned, _ = reconstruct_depth_baseline(*scene, _CANDIDATE)
    assert receipt["native_signal"]["noise_span"] == 0
    protected = (x < 10) & (y > 26)
    result, _ = enhance_master_v5(scene[0], aligned, protected_mask=protected, clarity=0.5)
    excluded = protected | ~aligned.valid_mask
    assert result.pixels[excluded].tobytes() == scene[0].pixels[excluded].tobytes()
    assert np.any(result.pixels[~excluded] != scene[0].pixels[~excluded])
    with pytest.raises(ValueError, match="native signal weight"):
        enhance_master_v5(scene[0], replace(aligned, metadata={**aligned.metadata, "native_signal": None}))


@pytest.mark.parametrize(
    "recipe", [_CANDIDATE, DepthMapRecipe("guided_bilinear_v7"), DepthMapRecipe("guided_bilinear_v8")], ids=["v6", "v7", "v8"]
)
def test_noise_aware_finish_binds_distinct_plan_to_verified_native_parent(request_case, tmp_path, recipe):
    cold = execute(request_case)
    warm = execute(replace(request_case, output_dir=tmp_path / "warm"))
    assert cold.depth_cache_misses == warm.depth_cache_hits == SessionFixture.calls == 1
    previous = run(prepare(LuxDepthV6Request(warm.output_root, tmp_path / "old", depth_maps=_REFERENCE)))
    candidate = run(prepare(LuxDepthV6Request(warm.output_root, tmp_path / "new", depth_maps=recipe)))
    assert previous.plan_sha256 != candidate.plan_sha256
    if recipe != _CANDIDATE:
        legacy = prepare(LuxDepthV6Request(warm.output_root, tmp_path / "reference", depth_maps=_CANDIDATE))
        assert candidate.plan_sha256 != legacy.plan.sha256
    assert SessionFixture.calls == 1
    verify_execution_evidence(candidate.output_root, source_root=warm.output_root, expected_plan_sha256=candidate.plan_sha256)
    with pytest.raises(ValueError):
        verify_execution_evidence(
            candidate.output_root, source_root=warm.output_root, expected_plan_sha256=previous.plan_sha256
        )
    for name in ("native-depth.npy", "native-sky.npy", "native-support.npy", "native-numeric-valid.npy"):
        expected = (cold.output_root / "input-0000" / name).read_bytes()
        assert (candidate.output_root / "input-0000" / name).read_bytes() == expected
    changed = execute(replace(request_case, output_dir=tmp_path / "changed", precision="fp16"))
    assert changed.depth_cache_hits == 0 and changed.depth_cache_misses == 1 and SessionFixture.calls == 2
    with pytest.raises(ValueError):
        verify_execution_evidence(
            candidate.output_root, source_root=changed.output_root, expected_plan_sha256=candidate.plan_sha256
        )
