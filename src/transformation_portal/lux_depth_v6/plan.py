"""Immutable, standalone V6 grading authority bound to a verified V5 parent.

This plan cannot authorize a managed job or new model inference. Physical paths
remain local bindings, while the portable plan identifies exact input evidence.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any, Callable

from transformation_portal.core.execution_plan import decode_bounded_json_object
from transformation_portal.ingest.canonical_json import canonicalize_json
from transformation_portal.lux_depth_v4.color_runtime import (
    COLOR_PROCESSING_MODULES,
    color_runtime_identity,
    validate_color_runtime_identity,
)
from transformation_portal.lux_depth_v4.io import directory_path
from transformation_portal.lux_depth_v5.photography import REGIONAL_REFINEMENT, STABLE_REFINEMENT
from transformation_portal.lux_depth_v5.preview import MAX_PREVIEW_BYTES

from .color import GradeRecipe, RenderRecipe
from .depth_maps import DepthMapRecipe
from .source import MAX_GRADE_IMAGE_PIXELS, SourceLimits, VerifiedV5Source, prepare_source

PLAN_SCHEMA = "tp.lux.grade.plan.v1"
DEPTH_PLAN_SCHEMA = "tp.lux.grade.plan.v2"
# Exact canonical depth_maps payloads for inventory validation only.
# Execution and replay still require the current closed recipe.
_INITIAL_V8_POLICY_SHA256 = "a864efb3bf0913583ada95865afa7a19aade91e64f3da9ce04a4c53825eea583"  # b0221b12
_REVISED_V8_POLICY_SHA256 = "4f63ddd260632042a1d5e88627a719fdec3a94b5e061257a702651f00dc04ad4"  # cddb23b9
_CONTINUITY_V8_POLICY_SHA256 = "6e3ae7ff43b80e713916e8b39ccd63a75f450a2e0578074e2f54cb684f29c7b6"  # a82691de
_MIXED_V8_POLICY_SHA256 = "263713925e642c28bfc37ee6de205eed82aab794d14e00a8969191d59bfbfab2"  # ee5a3b89
_PHASE_V8_POLICY_SHA256 = "a8c09bf7ae4d23ad9d4e166ba0f84f37f410a715a3afa92f9bffd9726131649f"  # 1cf4b8e4
_EXPOSURE_V8_POLICY_SHA256 = "6c73875a9d5ba2353819e26d81cb79b3c6ef832822f1550ad601b8e1b08f2657"  # fd3b94ed
_GRID_V8_POLICY_SHA256 = "f36228e59b2f05761526072400d0d1464e537007079112cb6778e6b86f62f12f"  # fdf079d4
_RESIDUAL_V8_POLICY_SHA256 = "795436b15949666c4e09b7fb2bc30bf48945ac664d273a334dc9dba44a3ffda1"  # 35026905
_CORNER_V8_POLICY_SHA256 = "86a27fb814cad5fed2981cb9c0153e9dfb91cb5c80a857d4a8eef4fce7163bb7"  # 6855c77e
_BORDER_V8_POLICY_SHA256 = "43f2f9b52536d8349addde97dfff4ba1827cd83321c3cdae0a63260038be1529"  # 1df711e0
_TURN_V8_POLICY_SHA256 = "c00022d44c9043f16dc281c53b4a20bd1b14679dc11694373ccc080fd7829050"  # d854a44d
_SEAM_V8_POLICY_SHA256 = "d6b9a0f9a5244efd3bfd84340a36f27bbdfafd29b8c56fd929c96f8422b54f63"  # 7a20e64a
_STABLE_MODULES = (
    "transformation_portal.lux_depth_v5.stable_exposure",
    "transformation_portal.lux_depth_v5.surface_continuity",
)
# The pre-CMS depth plan at 0528cbbc predates every detail recipe.
_PRE_CMS_REFINEMENTS = frozenset({"bilinear", "guided_bilinear_v3", "guided_bilinear_v4"})
_REGIONAL_MODULE = "transformation_portal.lux_depth_v5.regional_exposure"
MAX_PLAN_BYTES = 16 * 1024 * 1024
_MODULES = (
    "transformation_portal.lux_depth_v6.color",
    "transformation_portal.lux_depth_v6.reconstruction",
    "transformation_portal.lux_depth_v6.source",
    "transformation_portal.lux_depth_v6.plan",
    "transformation_portal.lux_depth_v6.pipeline",
    "transformation_portal.lux_depth_v6.products",
    "transformation_portal.lux_depth_v6.evidence",
    "transformation_portal.core.image_artifact",
    "transformation_portal.core.depth_evidence",
    "transformation_portal.lux_depth_v4.photography",
    "transformation_portal.lux_depth_v4.color_preparation",
    "transformation_portal.lux_depth_v4.color_preparation_evidence",
    "transformation_portal.lux_depth_v4.color_runtime",
    "transformation_portal.lux_depth_v5.photography",
    "transformation_portal.lux_depth_v5.preview",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def processing_identity(*, depth_maps: bool | DepthMapRecipe | None = False) -> dict[str, Any]:
    """Bind the implementation and numeric/encoding dependencies used by replay."""
    modules = {}
    refinement = depth_maps.refinement if isinstance(depth_maps, DepthMapRecipe) else depth_maps
    for name in _processing_modules(refinement):
        module = importlib.import_module(name)
        filename = module.__file__
        if filename is None or Path(filename).suffix != ".py":
            raise ValueError("V6 requires auditable Python source for its processing recipe")
        modules[name] = digest(Path(filename).read_bytes())
    return {
        "modules": modules,
        "dependencies": {name: version(name) for name in ("numpy", "Pillow", "scipy", "tifffile", "imagecodecs")},
        "color_preparation": color_runtime_identity(),
    }


def _processing_modules(refinement: bool | str | None) -> tuple[str, ...]:
    if not refinement:
        return _MODULES
    modules = _MODULES + ("transformation_portal.lux_depth_v6.depth_maps", _REGIONAL_MODULE)
    if refinement == STABLE_REFINEMENT:
        return modules + _STABLE_MODULES
    return modules


def depth_recipe(payload: dict[str, Any]) -> DepthMapRecipe | None:
    """Require a current executable recipe, even for a readable historical plan."""
    return DepthMapRecipe.from_payload(payload["depth_maps"]) if payload["schema"] == DEPTH_PLAN_SCHEMA else None


def _inventory_refinement(payload: dict[str, Any]) -> str | None:
    """Identify the required modules without upgrading an archived recipe."""
    if payload["schema"] != DEPTH_PLAN_SCHEMA:
        return None
    recorded = payload["depth_maps"]
    if digest(canonicalize_json(recorded)) in (
        _INITIAL_V8_POLICY_SHA256,
        _REVISED_V8_POLICY_SHA256,
        _CONTINUITY_V8_POLICY_SHA256,
        _MIXED_V8_POLICY_SHA256,
        _PHASE_V8_POLICY_SHA256,
        _EXPOSURE_V8_POLICY_SHA256,
        _GRID_V8_POLICY_SHA256,
        _RESIDUAL_V8_POLICY_SHA256,
        _CORNER_V8_POLICY_SHA256,
        _BORDER_V8_POLICY_SHA256,
        _TURN_V8_POLICY_SHA256,
        _SEAM_V8_POLICY_SHA256,
    ):
        return STABLE_REFINEMENT
    return DepthMapRecipe.from_payload(recorded).refinement


@dataclass(frozen=True)
class OutputLimits:
    max_output_bytes: int = 64 * 1024**3
    wall_time_seconds: int = 3600

    def __post_init__(self) -> None:
        for name, maximum in (("max_output_bytes", 1024**4), ("wall_time_seconds", 86400)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be a positive bounded integer")

    def to_payload(self) -> dict[str, int]:
        return {"max_output_bytes": self.max_output_bytes, "wall_time_seconds": self.wall_time_seconds}


@dataclass(frozen=True)
class GradePlan:
    canonical_bytes: bytes

    def __post_init__(self) -> None:
        if type(self.canonical_bytes) is not bytes or len(self.canonical_bytes) > MAX_PLAN_BYTES:
            raise ValueError("Grade plan must be bounded canonical JSON bytes")
        payload = decode_bounded_json_object(self.canonical_bytes)
        has_depth = payload.get("schema") == DEPTH_PLAN_SCHEMA
        keys = {"schema", "pipeline", "source", "grade", "render", "limits", "processing", "production_acceptance"}
        if has_depth:
            keys.add("depth_maps")
        if (
            set(payload) != keys
            or payload["schema"] not in (PLAN_SCHEMA, DEPTH_PLAN_SCHEMA)
            or payload["pipeline"] != "lux_depth_v6"
        ):
            raise ValueError("Invalid closed V6 grade plan")
        refinement = _inventory_refinement(payload)
        if canonicalize_json(payload) != self.canonical_bytes or payload["production_acceptance"] != "not_established":
            raise ValueError("Grade plan must be canonical and cannot authorize production acceptance")
        GradeRecipe.from_payload(payload["grade"])
        RenderRecipe.from_payload(payload["render"])
        limits = payload["limits"]
        if not isinstance(limits, dict) or set(limits) != {"max_output_bytes", "wall_time_seconds"}:
            raise ValueError("Invalid V6 output limits")
        OutputLimits(**limits)
        source = payload["source"]
        if not isinstance(source, dict) or set(source) != {"digest", "plan_sha256", "evidence_sha256", "images", "limits"}:
            raise ValueError("Invalid V6 source binding")
        source_limits = source["limits"]
        if not isinstance(source_limits, dict) or set(source_limits) != {"max_input_bytes", "max_pixels", "memory_mib"}:
            raise ValueError("Invalid V6 source limits")
        SourceLimits(**source_limits)
        for name in ("digest", "plan_sha256", "evidence_sha256"):
            _require_digest(source[name])
        images = source["images"]
        if not isinstance(images, list) or not 1 <= len(images) <= 1024:
            raise ValueError("V6 requires a bounded nonempty image inventory")
        identifiers = []
        for item in images:
            image_keys = {"input_id", "shape", "master_sha256"} | ({"native_shape"} if has_depth else set())
            if not isinstance(item, dict) or set(item) != image_keys:
                raise ValueError("Invalid V6 source image")
            identifier = item["input_id"]
            if (
                not isinstance(identifier, str)
                or not identifier
                or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in identifier)
            ):
                raise ValueError("Invalid V6 image identifier")
            identifiers.append(identifier)
            shape = item["shape"]
            if (
                not isinstance(shape, list)
                or len(shape) != 2
                or any(type(n) is not int or not 1 <= n <= MAX_GRADE_IMAGE_PIXELS for n in shape)
            ):
                raise ValueError("Invalid V6 image dimensions")
            if shape[0] * shape[1] > MAX_GRADE_IMAGE_PIXELS:
                raise ValueError("V6 image exceeds the pixel ceiling")
            if has_depth:
                native = item["native_shape"]
                if (
                    not isinstance(native, list)
                    or len(native) != 2
                    or any(type(n) is not int or not 1 <= n <= MAX_GRADE_IMAGE_PIXELS for n in native)
                    or native[0] * native[1] > MAX_GRADE_IMAGE_PIXELS
                ):
                    raise ValueError("Invalid V6 native depth dimensions")
            _require_digest(item["master_sha256"])
        if identifiers != sorted(set(identifiers)):
            raise ValueError("V6 image inventory must be sorted and unique")
        processing = payload["processing"]
        if not isinstance(processing, dict) or set(processing) not in (
            {"modules", "dependencies"},
            {"modules", "dependencies", "color_preparation"},
        ):
            raise ValueError("Invalid V6 processing identity")
        expected_modules = set(_processing_modules(refinement))
        # Enumerate only inventories emitted by each generation. Runtime
        # authorization still compares every digest with the current identity.
        if "color_preparation" in processing:
            validate_color_runtime_identity(processing["color_preparation"])
            inventories = [expected_modules]
            if refinement is not None and refinement not in (REGIONAL_REFINEMENT, STABLE_REFINEMENT):
                inventories.append(expected_modules - {_REGIONAL_MODULE})
        else:
            if refinement is not None and refinement not in _PRE_CMS_REFINEMENTS:
                raise ValueError("V6 processing source inventory differs")
            inventories = [expected_modules - COLOR_PROCESSING_MODULES - {_REGIONAL_MODULE}]
        if not isinstance(processing["modules"], dict) or set(processing["modules"]) not in inventories:
            raise ValueError("V6 processing source inventory differs")
        for value in processing["modules"].values():
            _require_digest(value)
        dependencies = processing["dependencies"]
        if not isinstance(dependencies, dict) or set(dependencies) != {"numpy", "Pillow", "scipy", "tifffile", "imagecodecs"}:
            raise ValueError("V6 processing dependencies differ")
        if any(type(value) is not str or not value or len(value) > 128 for value in dependencies.values()):
            raise ValueError("V6 dependency versions must be bounded strings")
        if (
            "color_preparation" in processing
            and processing["color_preparation"]["imagecodecs_version"] != dependencies["imagecodecs"]
        ):
            raise ValueError("V6 CMS differs from the processing dependency")
        validate_resources(payload)

    @property
    def sha256(self) -> str:
        return digest(self.canonical_bytes)

    def to_payload(self) -> dict[str, Any]:
        return decode_bounded_json_object(self.canonical_bytes)


def _require_digest(value: Any) -> None:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected lowercase SHA256")


def validate_resources(payload: dict[str, Any]) -> None:
    """Apply the same complete admission at preparation, execution, and replay.

    GradePlan validates payload structure before this cross-field check. Three
    float RGB masters, optional float alpha, and RGBA TIFF consume at most 48
    bytes/pixel. Every image separately reserves its bounded PNG and metadata;
    canonical plan and completion each receive their own full byte allowance.
    """
    source = payload["source"]
    limits = source["limits"]
    reserve = 2 * MAX_PLAN_BYTES
    has_depth = payload["schema"] == DEPTH_PLAN_SCHEMA
    for image in source["images"]:
        pixels = image["shape"][0] * image["shape"][1]
        if pixels > limits["max_pixels"]:
            raise ValueError("V6 image exceeds its admitted per-image pixel budget")
        native_pixels = image["native_shape"][0] * image["native_shape"][1] if has_depth else 0
        memory = pixels * (320 if has_depth else 256) + native_pixels * 128 + 256 * 1024**2
        if has_depth and payload["depth_maps"]["refinement"] == STABLE_REFINEMENT:
            # Account for a temporary calibrated surface, spatial support
            # and held-out regression scratch, even for a tiny master.
            memory += native_pixels * 256 + pixels * 16
        if memory > limits["memory_mib"] * 1024**2:
            raise ValueError("V6 image exceeds conservative reconstruction/replay memory admission")
        reserve += pixels * 48 + MAX_PREVIEW_BYTES + 2 * 1024**2
        if has_depth:
            # Four native carriers, five aligned carriers (including optional
            # calibrated meters), float TIFF, bounded scalar PNGs and headers.
            reserve += native_pixels * 7 + pixels * 18 + 12 * 1024**2
    if reserve > payload["limits"]["max_output_bytes"]:
        raise ValueError("V6 output reservation exceeds the admitted byte budget")


@dataclass(frozen=True)
class LuxDepthV6Request:
    input_dir: Path
    output_dir: Path
    grade: GradeRecipe = field(default_factory=GradeRecipe)
    render: RenderRecipe = field(default_factory=RenderRecipe)
    source_limits: SourceLimits = field(default_factory=SourceLimits)
    output_limits: OutputLimits = field(default_factory=OutputLimits)
    depth_maps: DepthMapRecipe | None = None


@dataclass(frozen=True)
class PreparedLuxExecutionV6:
    plan: GradePlan
    source: VerifiedV5Source
    output_root: Path

    @property
    def canonical_plan_bytes(self) -> bytes:
        return self.plan.canonical_bytes


def source_binding(source: VerifiedV5Source, *, depth_maps: bool = False) -> dict[str, Any]:
    return {
        "digest": source.source_digest,
        "plan_sha256": digest(source.canonical_plan_bytes),
        "evidence_sha256": digest(source.canonical_evidence_bytes),
        "limits": source.limits.to_payload(),
        "images": [
            {
                "input_id": image.input_id,
                "shape": list(image.shape),
                "master_sha256": image.master_sha256,
                **({"native_shape": image.descriptor["depth"]["shape"]} if depth_maps else {}),
            }
            for image in source.images
        ],
    }


def prepare(request: LuxDepthV6Request, *, cancellation: Callable[[], bool] | None = None) -> PreparedLuxExecutionV6:
    """Read-only planning verifies the complete parent without loading a model."""
    if type(request) is not LuxDepthV6Request:
        raise TypeError("V6 preparation requires LuxDepthV6Request")
    for value, expected in (
        (request.grade, GradeRecipe),
        (request.render, RenderRecipe),
        (request.source_limits, SourceLimits),
        (request.output_limits, OutputLimits),
    ):
        if type(value) is not expected:
            raise TypeError("V6 request requires exact typed recipes and limits")
    if request.depth_maps is not None and type(request.depth_maps) is not DepthMapRecipe:
        raise TypeError("V6 depth maps require an exact typed recipe")
    output = directory_path(request.output_dir, allow_missing=True)
    source_root = directory_path(request.input_dir)
    if output.exists() or not output.parent.is_dir():
        raise ValueError("V6 output must be new with an existing parent")
    if output.is_relative_to(source_root) or source_root.is_relative_to(output):
        raise ValueError("V6 output and parent evidence must be disjoint")
    source = prepare_source(source_root, limits=request.source_limits, cancellation=cancellation)
    payload = {
        "schema": DEPTH_PLAN_SCHEMA if request.depth_maps is not None else PLAN_SCHEMA,
        "pipeline": "lux_depth_v6",
        "source": source_binding(source, depth_maps=request.depth_maps is not None),
        "grade": request.grade.to_payload(),
        "render": request.render.to_payload(),
        "limits": request.output_limits.to_payload(),
        "processing": processing_identity(depth_maps=request.depth_maps),
        "production_acceptance": "not_established",
    }
    if request.depth_maps is not None:
        payload["depth_maps"] = request.depth_maps.to_payload()
    return PreparedLuxExecutionV6(GradePlan(canonicalize_json(payload)), source, output)
