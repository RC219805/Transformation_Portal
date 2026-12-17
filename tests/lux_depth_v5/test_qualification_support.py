"""Reproduce how shared validity losses affect synthetic boundary comparisons for PR #2413."""

from __future__ import annotations

import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import minimum_filter

from transformation_portal.ingest.canonical_json import canonicalize_json
from transformation_portal.lux_depth_v5 import evaluation as ev

pytestmark = pytest.mark.unit

NAMES = ("control", "candidate")
SEED = "PR2413-scoring-support-20261215-fixed-v1"
SIDES = (25, 55, 36, 42)


def _scene(root: Path, index: int, holes: int) -> dict:
    group, slot = divmod(index, 4)
    side = SIDES[slot]
    top, left = 6 + 2 * group, 7 + 2 * slot
    bottom, right = top + side, left + side
    truth = np.full((102, 102), 0.25, np.float32)
    truth[top:bottom, left:right] = 0.75

    # Label both endpoints of each square edge independently of prediction extraction.
    labels = np.zeros(truth.shape, bool)
    labels[[top - 1, top, bottom - 1, bottom], left:right] = True
    labels[top:bottom, [left - 1, left, right - 1, right]] = True
    control, candidate = truth.copy(), truth.copy()
    if slot == 0:
        control[80, 80:82] = 0.75
    elif slot == 1:
        candidate[80, 80:82] = 0.75
    else:
        candidate[top:bottom, left:right] = 0.76

    domain = np.ones_like(labels)
    valid = domain.copy()
    valid[80, 80 : 80 + holes] = False
    centers = minimum_filter(valid, size=3, mode="constant", cval=0)
    assert centers.sum() == 10000 - (0, 9, 12)[holes]
    assert labels.sum() == (labels & centers).sum() == 8 * side - 4

    def save(tag, values):
        path = root / f"v{index:02}-{tag}.npy"
        np.save(path, values, allow_pickle=False)
        return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}

    source = hashlib.sha256(truth.tobytes()).hexdigest()
    grid = {"height": 102, "width": 102, "coordinate_space": "canonical_master"}
    shared = {
        "source_sha256": source,
        "grid_sha256": hashlib.sha256(canonicalize_json(grid)).hexdigest(),
        "semantics": "relative_distance",
        "units": "arbitrary",
    }
    return {
        "scene_id": f"v{index:02}",
        "independence_group": f"p{group}",
        "source_sha256": source,
        "grid": grid,
        "reference": {
            **shared,
            "depth": None,
            "boundaries": save("labels", labels),
            "valid_mask": save("ref", domain),
            "ordinal_pairs": [],
            "provenance": {"kind": "synthetic_depth", "method": "analytic square", "uncertainty_m": None},
        },
        "predictions": {
            name: {
                **shared,
                "depth": save(name, depth),
                "valid_mask": save(f"{name}-valid", valid),
                "recipe_sha256": hashlib.sha256(name.encode()).hexdigest(),
                "boundary_threshold": 0.01,
            }
            for name, depth in zip(NAMES, (control, candidate), strict=True)
        },
        "evaluation_mask": save("eval", domain),
    }


@pytest.mark.parametrize(
    "affected,holes,hidden,mean,lower",
    [
        pytest.param((), 0, 0, 3 / 1100, 3 / 1100, id="full"),
        pytest.param((0,), 1, 7, 8017 / 4323000, 157 / 1441000, id="single"),
        pytest.param((0,), 2, 8, 19 / 11000, -3 / 11000, id="adjacent"),
        pytest.param((0, 4), 1, 14, 1061 / 1080750, -1651 / 2161500, id="two_views"),
        pytest.param((0, 4, 8, 12, 16), 1, 35, -283 / 172920, -283 / 172920, id="five_views"),
    ],
)
def test_joint_exclusions_can_reverse_boundary_comparison_with_all_labels(tmp_path, affected, holes, hidden, mean, lower):
    manifest = {
        "schema": ev.MANIFEST_SCHEMA,
        "baseline": "control",
        "candidate": "candidate",
        "settings": {"boundary_tolerance_px": 1.0, "bootstrap_samples": 2000, "minimum_independent_groups": 5},
        "scenes": [_scene(tmp_path, i, holes if i in affected else 0) for i in range(20)],
    }
    path = tmp_path / "manifest.json"
    path.write_bytes(canonicalize_json(manifest))
    report = ev.evaluate_manifest(path)
    scenes = report["scenes"]
    assert [s["independence_group"] for s in scenes] == [f"p{i // 4}" for i in range(20)]
    false_edges = np.zeros(2, dtype=int)
    deltas = []
    for i, scene in enumerate(scenes):
        control, candidate = (scene["predictions"][name]["boundary"] for name in NAMES)
        for j, result in enumerate((control, candidate)):
            assert result["reference_pixels"] == 8 * SIDES[i % 4] - 4
            assert result["recall"] == 1.0
            false_edges[j] += result["predicted_pixels"] - result["reference_pixels"]
        deltas.append(candidate["f1"] - control["f1"])
    # Each arm starts with one isolated two-pixel island per property, adding eight unmatched edges.
    assert tuple(false_edges) == (40 - hidden, 40)

    # Keep draws paired across changing manifests and cross-check all 5**5 ordered property resamples.
    metric = ev._comparison(scenes, NAMES, report["settings"], SEED)["metrics"]["boundary.f1"]
    assert (metric["paired_scenes"], metric["independent_groups"]) == (20, 5)
    assert metric["mean_delta"] == pytest.approx(mean, abs=1e-12)
    groups = np.array(deltas).reshape(5, 4).mean(axis=1)
    draws = np.array(list(product(range(5), repeat=5)))
    exact = np.percentile(groups[draws].mean(axis=1), [2.5, 97.5])
    assert metric["uncertainty"]["mean_delta_interval"] == pytest.approx(exact, abs=1e-12)
    assert exact[0] == pytest.approx(lower, abs=1e-12)
    assert report["production_acceptance"] == report["comparison"]["promotion"] == "not_established"
