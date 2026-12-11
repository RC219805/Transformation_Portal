from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import os
import re
import shlex
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from email.parser import BytesParser
from email.policy import default as email_policy
from functools import lru_cache, partial
from importlib.util import find_spec
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Tuple,
)
from unicodedata import normalize
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler as fastapi_request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response, StreamingResponse

from transformation_portal.api.docs import create_api_docs_router
from transformation_portal.api.routes import JobRouteHandlers, create_jobs_router
from transformation_portal.api.routes.photographic_review import create_photographic_review_router
from transformation_portal.api.v1 import (
    ConfigMetadataEnvelope,
    ConfigPreviewEnvelope,
    HealthzResponse,
    JobBriefData,
    JobCreateRequest,
    JobEnvelope,
    JobsListData,
    JobsListEnvelope,
    JobStatusData,
    JobStatusEnvelope,
    PortalEventEnvelope,
    PortalRumIngestEnvelope,
    PresetsEnvelope,
    ReadinessEnvelope,
    ReadyResponse,
    UploadStagingEnvelope,
)
from transformation_portal.api.v1.jobs import JobSubmissionData, JobSubmissionEnvelope
from transformation_portal.api.v1.output_directories import OutputDirectoryEnvelope, OutputDirectoryRequest
from transformation_portal.api.v1.uploads import UploadReceiptData, UploadReceiptEnvelope
from transformation_portal.core.security.frontdoor_identity import (
    ACTOR_ASSERTION_HEADER,
    IdentityAssertionError,
    IdentityConfigurationError,
    parse_actor_tenants,
    verify_actor_assertion,
)
from transformation_portal.core.security.path_safety import resolve_rejecting_symlink_loops
from transformation_portal.core.security.tenant import (
    TenantAwareFSGuard,
    TenantContext,
    TenantError,
    TenantManager,
    TenantPolicy,
)
from transformation_portal.determinism.trace import TraceContext, get_or_create_trace_context
from transformation_portal.ingest.upload_staging import (
    DEFAULT_CAPTURE_METADATA_CONFIG_PATH,
    DEFAULT_CAPTURE_METADATA_SCHEMA_PATH,
    IncomingUpload,
    UploadStagingError,
    cleanup_expired_batches,
    parse_client_manifest_relative_paths,
    stage_upload_batch,
)
from transformation_portal.lux_depth_v3.model_registry import resolve_model_spec, resolve_registry_key, visible_cli_model_specs
from transformation_portal.orchestrator import (
    JobEventStore,
    JobNotFoundError,
    JobRecord,
    JobRepository,
    OperationalAuditRecord,
)
from transformation_portal.orchestrator import execution_process as _execution_process
from transformation_portal.orchestrator import execution_summary as _execution_summary
from transformation_portal.orchestrator import (
    get_job_event_store,
    get_job_repository,
    get_operational_audit_store,
)
from transformation_portal.orchestrator.artifact_limits import configured_max_indexed_artifacts
from transformation_portal.orchestrator.artifact_store import ArtifactNotFoundError as StoreArtifactNotFoundError
from transformation_portal.orchestrator.artifact_store import ArtifactPathValidationError as StoreArtifactPathValidationError
from transformation_portal.orchestrator.artifact_store import (
    ArtifactStore,
    ArtifactStoreError,
    get_artifact_store,
)
from transformation_portal.orchestrator.artifact_store.generation_cleanup import cleanup_terminal_generation
from transformation_portal.orchestrator.dispatch import DispatchLocator, current_dispatch_fence
from transformation_portal.orchestrator.execution_diagnostics import annotate_job_failure
from transformation_portal.orchestrator.queue import (
    JobEnqueueRequest,
    QueueBroker,
    QueueBrokerError,
    get_queue_broker,
)
from transformation_portal.orchestrator.queue.locator import RedisLocatorQueueBroker
from transformation_portal.orchestrator.recovery import sweep_orphaned_jobs
from transformation_portal.orchestrator.storage import get_operational_record_store as _configured_operational_record_store
from transformation_portal.orchestrator.storage.operational import AdmissionRejected
from transformation_portal.orchestrator.submissions import (
    SubmissionConflict,
    SubmissionIdentity,
    SubmissionReceipt,
    submission_intent,
    submission_owner,
    validate_submission_key,
    verified_actor_owner,
)
from transformation_portal.orchestrator.worker import WorkerConfig, run_worker_forever
from transformation_portal.portal import archive_index_preflight as _portal_archive_index_preflight
from transformation_portal.portal import asset_bundle as _portal_asset_bundle
from transformation_portal.portal import job_artifacts as _portal_job_artifacts
from transformation_portal.portal import json_payload as _portal_json_payload
from transformation_portal.portal import path_security as _portal_path_security
from transformation_portal.portal import sam2_checkpoint_security as _portal_sam2_checkpoint_security
from transformation_portal.portal.asset_bundle import (
    PORTAL_ASSET_CACHE_CONTROL,
    PORTAL_ASSET_FINGERPRINT_LENGTH,
    PORTAL_ASSET_FINGERPRINT_PARAM,
    PORTAL_ASSET_MANIFEST,
    PORTAL_ASSET_MANIFEST_PATH,
    PORTAL_ASSET_MEDIA_TYPES,
    PORTAL_ASSET_PATHS,
    PORTAL_ASSETS_DIR,
    PORTAL_ASSETS_DIR_REAL,
    PORTAL_CSS_TEMPLATE_PATH,
    PORTAL_CSS_TEMPLATE_TOKENS,
    PORTAL_DIRECT_FINGERPRINT_ASSET_NAMES,
    PORTAL_HTML,
    PORTAL_HTML_TEMPLATE_TOKENS,
    PORTAL_IMMUTABLE_ASSET_CACHE_CONTROL,
    PortalAssetBundle,
    PortalAssetSpec,
    PortalRenderedTextAsset,
)
from transformation_portal.portal.job_artifacts import (
    AbsoluteArtifactPathError,
    ArtifactPathOutsideJobOutputDirError,
    ArtifactPathValidationError,
    InvalidArtifactPathError,
    JobRunMetadata,
)
from transformation_portal.portal.output_directories import OutputDirectoryConflict, allocate_output_directory
from transformation_portal.portal.photographic_review_access import AppReviewAccess, forget_review_for_job
from transformation_portal.portal.readiness_redaction import (
    DA3_CANARY_RUNTIME_NOTE_PREFIX,
    redact_pipeline_readiness_host_details,
)
from transformation_portal.portal.sam2_checkpoint_security import (
    ManagedSam2CheckpointValidationResult,
    _ManagedSam2BoundedChecksumCache,
    _ManagedSam2ChecksumCacheEntry,
    _Sam2CacheKey,
)
from transformation_portal.vlm_captioning.fastvlm_runtime import (
    FASTVLM_CHECKPOINT_DIRS,
    default_fastvlm_runtime_root,
    resolve_fastvlm_model_path,
)

if TYPE_CHECKING:
    from transformation_portal.ingest.upload_staging import StagedUploadResult
    from transformation_portal.orchestrator.execution_policy import ExecutionPolicy
    from transformation_portal.orchestrator.job_execution import JobExecutionService
    from transformation_portal.orchestrator.storage.operational import PostgresOperationalRecordStore
    from transformation_portal.orchestrator.upload_receipts import PostgresUploadReceiptStore

# ----------------------------
# In-memory job store (MVP)
# ----------------------------

LOGGER = logging.getLogger(__name__)
_PORTAL_EVENT_LOG_WRITE_LOCK = threading.Lock()
_MANAGED_SAM2_CHECKSUM_CACHE_LOCK = threading.Lock()
_PILOT_TENANT_MANAGER: Optional[TenantManager] = None

# Optionally suppress successful /healthz and /ready access-log lines so
# operator log streams stay focused on actionable failures. Errors are never
# suppressed. Controlled via TP_LOG_HEALTHCHECKS=0 (default keeps the lines).
try:
    from transformation_portal.core.observability.log_classification import (
        install_healthcheck_log_filter as _install_healthcheck_log_filter,
    )

    _install_healthcheck_log_filter()
except Exception:  # pragma: no cover - observability never blocks startup
    LOGGER.debug("healthcheck log filter unavailable", exc_info=True)


def _env_csv(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if raw is None:
        return default
    values = [item.strip() for item in raw.split(",")]
    return [value for value in values if value]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(minimum, parsed)


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    return max(minimum, parsed)


def _env_rollout_percent(name: str, default: int = 0) -> int:
    return min(100, _env_int(name, default, minimum=0))


def _stable_rollout_bucket(key: str) -> int:
    normalized = str(key or "").strip().lower()
    if not normalized:
        return 100
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def _portal_rollout_cohort_key(
    actor: Optional[Mapping[str, Any]] = None,
    *,
    default: str = "direct-debug",
) -> str:
    actor_mapping = actor if isinstance(actor, Mapping) else {}
    return (
        str(
            actor_mapping.get("username")
            or actor_mapping.get("accessEmail")
            or actor_mapping.get("role")
            or os.getenv("TP_PORTAL_DIRECT_DEBUG_COHORT_KEY", default)
        )
        .strip()
        .lower()
    )


def _portal_artifact_viewer_modal_enabled(actor: Optional[Mapping[str, Any]] = None) -> bool:
    return _portal_rollout_enabled("TP_PORTAL_ARTIFACT_VIEWER_MODAL_ROLLOUT_PERCENT", actor)


def _portal_review_surface_deferred_enabled(actor: Optional[Mapping[str, Any]] = None) -> bool:
    return _portal_rollout_enabled("TP_PORTAL_REVIEW_SURFACE_DEFER_ROLLOUT_PERCENT", actor)


def _portal_rollout_enabled(env_name: str, actor: Optional[Mapping[str, Any]] = None) -> bool:
    rollout_percent = _env_rollout_percent(env_name, 0)
    if rollout_percent <= 0:
        return False
    cohort_key = _portal_rollout_cohort_key(actor)
    if not cohort_key:
        return False
    return _stable_rollout_bucket(cohort_key) < rollout_percent


def _portal_rum_enabled(actor: Optional[Mapping[str, Any]] = None) -> bool:
    if not _env_bool("TP_PORTAL_RUM_ENABLED", False):
        return False
    return _portal_rollout_enabled("TP_PORTAL_RUM_ROLLOUT_PERCENT", actor)


def _portal_staged_uploads_enabled(actor: Optional[Mapping[str, Any]] = None) -> bool:
    if not _env_bool("TP_PORTAL_UPLOAD_STAGING_ENABLED", False):
        return False
    return _portal_rollout_enabled("TP_PORTAL_STAGED_UPLOADS_ROLLOUT_PERCENT", actor)


def _portal_fastvlm_captioning_enabled(actor: Optional[Mapping[str, Any]] = None) -> bool:
    if not _env_bool("TP_PORTAL_FASTVLM_CAPTIONING_ENABLED", False):
        return False
    return _portal_rollout_enabled("TP_PORTAL_FASTVLM_CAPTIONING_ROLLOUT_PERCENT", actor)


REPO_ROOT = Path(__file__).resolve().parent
PORTAL_OUTPUT_DIRECTORY_ROUTE = "/v1/portal/output-directories"
PORTAL_VIDEO_ASSET_NAME = "dna-portal-video-2.mp4"
PORTAL_VIDEO_PATH = REPO_ROOT / "public" / "video" / PORTAL_VIDEO_ASSET_NAME

_PORTAL_ASSET_BUNDLE_APP_GLOBALS = (
    "REPO_ROOT",
    "PORTAL_HTML",
    "PORTAL_ASSETS_DIR",
    "PORTAL_ASSETS_DIR_REAL",
    "PORTAL_ASSET_MANIFEST_PATH",
    "PORTAL_ASSET_CACHE_CONTROL",
    "PORTAL_IMMUTABLE_ASSET_CACHE_CONTROL",
    "PORTAL_ASSET_FINGERPRINT_PARAM",
    "PORTAL_ASSET_FINGERPRINT_LENGTH",
    "PORTAL_CSS_TEMPLATE_PATH",
    "PORTAL_DIRECT_FINGERPRINT_ASSET_NAMES",
    "PORTAL_CSS_TEMPLATE_TOKENS",
    "PORTAL_HTML_TEMPLATE_TOKENS",
    "PORTAL_ASSET_MANIFEST",
    "PORTAL_ASSET_PATHS",
    "PORTAL_ASSET_MEDIA_TYPES",
)


@contextmanager
def _portal_asset_bundle_app_context() -> Iterator[None]:
    saved = {name: getattr(_portal_asset_bundle, name) for name in _PORTAL_ASSET_BUNDLE_APP_GLOBALS}
    try:
        for name in _PORTAL_ASSET_BUNDLE_APP_GLOBALS:
            setattr(_portal_asset_bundle, name, globals()[name])
        yield
    finally:
        for name, value in saved.items():
            setattr(_portal_asset_bundle, name, value)


def _copy_portal_cache_api(wrapper: Callable[..., Any], cached: Callable[..., Any]) -> None:
    for attr_name in ("cache_clear", "cache_info", "cache_parameters"):
        if hasattr(cached, attr_name):
            setattr(wrapper, attr_name, getattr(cached, attr_name))


def _load_portal_asset_manifest() -> Dict[str, PortalAssetSpec]:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._load_portal_asset_manifest()


def _portal_asset_signature(path: Path) -> Tuple[str, int, int]:
    return _portal_asset_bundle._portal_asset_signature(path)


def _fingerprint_bytes(payload: bytes) -> str:
    return _portal_asset_bundle._fingerprint_bytes(payload)


def _portal_asset_route_path(asset_name: str) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_route_path(asset_name)


def _portal_asset_versioned_url(asset_name: str, fingerprint: str) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_versioned_url(asset_name, fingerprint)


def _render_portal_template(template_text: str, replacements: Mapping[str, str], *, template_name: str) -> str:
    return _portal_asset_bundle._render_portal_template(template_text, replacements, template_name=template_name)


def _portal_direct_asset_signature(asset_name: str) -> Tuple[str, int, int]:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_direct_asset_signature(asset_name)


def _build_portal_direct_asset_fingerprint(asset_name: str, signature: Tuple[str, int, int]) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._build_portal_direct_asset_fingerprint(asset_name, signature)


def _get_portal_direct_asset_fingerprint(asset_name: str) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._get_portal_direct_asset_fingerprint(asset_name)


def _portal_css_dependency_asset_names() -> Tuple[str, ...]:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_css_dependency_asset_names()


def _portal_css_signature() -> Tuple[object, ...]:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_css_signature()


def _build_portal_css_asset(signature: Tuple[object, ...]) -> PortalRenderedTextAsset:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._build_portal_css_asset(signature)


def _get_portal_css_asset() -> PortalRenderedTextAsset:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._get_portal_css_asset()


def _portal_html_signature() -> Tuple[object, ...]:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_html_signature()


def _build_portal_asset_bundle(signature: Tuple[object, ...]) -> PortalAssetBundle:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._build_portal_asset_bundle(signature)


def _get_portal_asset_bundle() -> PortalAssetBundle:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._get_portal_asset_bundle()


def _requested_portal_asset_fingerprint(request: Request) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._requested_portal_asset_fingerprint(request)


def _portal_asset_cache_control(current_fingerprint: str, requested_fingerprint: str) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_cache_control(current_fingerprint, requested_fingerprint)


def _portal_asset_etag(fingerprint: str) -> str:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_etag(fingerprint)


def _portal_asset_request_etag_matches(request: Request, current_etag: str) -> bool:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_request_etag_matches(request, current_etag)


def _portal_asset_not_modified_response(*, etag: str, cache_control: str) -> Response:
    with _portal_asset_bundle_app_context():
        return _portal_asset_bundle._portal_asset_not_modified_response(etag=etag, cache_control=cache_control)


_copy_portal_cache_api(_build_portal_direct_asset_fingerprint, _portal_asset_bundle._build_portal_direct_asset_fingerprint)
_copy_portal_cache_api(_build_portal_css_asset, _portal_asset_bundle._build_portal_css_asset)
_copy_portal_cache_api(_build_portal_asset_bundle, _portal_asset_bundle._build_portal_asset_bundle)


ARCHIVE_GOVERNANCE_SCRIPT = REPO_ROOT / "tools" / "archive_governance.py"
ARCHIVE_RIGHTS_POLICY_ROOT = REPO_ROOT / "policy" / "archive"
LUX_DEPTH_MODULE = "transformation_portal.lux_depth_v3"
APP_VERSION = "0.3.0"


def _normalize_root_path(value: str | Path) -> Path:
    return _portal_path_security._normalize_root_path(value, repo_root=REPO_ROOT)


def _default_allowed_path_roots() -> List[Path]:
    return _portal_path_security._default_allowed_path_roots(repo_root=REPO_ROOT)


def _env_path_roots(name: str, default: List[Path]) -> List[Path]:
    return _portal_path_security._env_path_roots(name, default, repo_root=REPO_ROOT, logger=LOGGER)


def _portal_telemetry_sink_path_from_env(name: str) -> Optional[Path]:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return None
    try:
        return _portal_path_security.validate_portal_telemetry_sink_path(raw_value, repo_root=REPO_ROOT)
    except _portal_path_security.PathSecurityValidationError as exc:
        raise RuntimeError(f"{name} violates portal telemetry sink path policy: {exc}") from exc


def _lux_depth_runner_command() -> List[str]:
    return [sys.executable, "-m", LUX_DEPTH_MODULE]


def _lux_depth_runner_available() -> bool:
    try:
        module_spec = find_spec(LUX_DEPTH_MODULE)
        if module_spec is None:
            return False
        if module_spec.submodule_search_locations is not None:
            return find_spec(f"{LUX_DEPTH_MODULE}.__main__") is not None
        return True
    except (ImportError, ValueError):
        return False


def _resolve_untrusted_request_path(path_value: str) -> Path:
    return _portal_path_security._resolve_untrusted_request_path(path_value, repo_root=REPO_ROOT)


def _portal_path_security_error(exc: _portal_path_security.PathSecurityValidationError) -> "_PortalValidationReasonError":
    return _PortalValidationReasonError(str(exc), reason=exc.reason)


def _validate_path_against_roots(
    path_value: str,
    allowed_roots: List[Path],
) -> str:
    return str(_resolve_allowed_request_path(path_value, allowed_roots))


def _resolve_allowed_request_path(
    path_value: str,
    allowed_roots: List[Path],
) -> Path:
    try:
        return _portal_path_security._resolve_allowed_request_path(path_value, allowed_roots, repo_root=REPO_ROOT)
    except _portal_path_security.PathSecurityValidationError as exc:
        raise _portal_path_security_error(exc) from None


def _resolved_portal_upload_root() -> Path:
    return _resolve_allowed_request_path(str(PORTAL_UPLOAD_ROOT), ALLOWED_INPUT_ROOTS)


def _path_is_within_root(resolved_path: Path, root: Path) -> bool:
    return _portal_path_security._path_is_within_root(resolved_path, root)


def _trusted_allowed_entry(
    resolved_path: Path,
    allowed_roots: List[Path],
) -> Optional[Path]:
    return _portal_path_security._trusted_allowed_entry(resolved_path, allowed_roots)


_UNSAFE_PATH_SEGMENT_RE = _portal_path_security._UNSAFE_PATH_SEGMENT_RE


def _trusted_existing_dir(value: str, allowed_roots: List[Path]) -> Optional[Path]:
    """Return ``value`` as a trusted existing directory inside an allowed root.

    Resolves the user-supplied string against the allowlist and then walks
    each segment via :func:`_trusted_allowed_entry` (``iterdir`` based). When
    the full path resolves to an existing directory, the trusted ``Path`` is
    returned; otherwise ``None``. Callers must not pass any other user-derived
    string to subsequent filesystem APIs.
    """

    return _portal_path_security._trusted_existing_dir(value, allowed_roots, repo_root=REPO_ROOT)


def _trusted_creatable_dir(value: str, allowed_roots: List[Path]) -> Optional[Path]:
    """Return ``value`` as a trusted directory path safe to ``mkdir`` later.

    Walks each existing segment via ``Path.iterdir()`` (so pre-existing
    components are validated against the parent's children rather than
    by-string) and validates the names of any non-existent trailing segments
    against :data:`_UNSAFE_PATH_SEGMENT_RE` to defeat traversal injection.
    """

    return _portal_path_security._trusted_creatable_dir(value, allowed_roots, repo_root=REPO_ROOT)


def _ensure_safe_regular_file_path(path_value: Path, allowed_roots: List[Path]) -> Path:
    try:
        return _portal_path_security._ensure_safe_regular_file_path(path_value, allowed_roots, repo_root=REPO_ROOT)
    except _portal_path_security.PathSecurityValidationError as exc:
        raise _portal_path_security_error(exc) from exc.__cause__


_MANAGED_SAM2_REASON_MESSAGES = _portal_sam2_checkpoint_security._MANAGED_SAM2_REASON_MESSAGES
_MANAGED_SAM2_CHECKSUM_CACHE: _ManagedSam2BoundedChecksumCache = _ManagedSam2BoundedChecksumCache()


def _managed_sam2_reason_message(reason: str) -> str:
    return _portal_sam2_checkpoint_security._managed_sam2_reason_message(reason)


def _managed_sam2_checksum_cache_key(path: Path) -> _Sam2CacheKey:
    return _portal_sam2_checkpoint_security._managed_sam2_checksum_cache_key(path)


def _clear_managed_sam2_checksum_cache() -> None:
    _portal_sam2_checkpoint_security._clear_managed_sam2_checksum_cache(
        _MANAGED_SAM2_CHECKSUM_CACHE,
        _MANAGED_SAM2_CHECKSUM_CACHE_LOCK,
    )


def _hash_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    return _portal_sam2_checkpoint_security._hash_file_sha256(path, chunk_size)


def _cached_managed_sam2_checksum_result(path: Path) -> _ManagedSam2ChecksumCacheEntry:
    try:
        return _portal_sam2_checkpoint_security._cached_managed_sam2_checksum_result(
            path,
            trusted_sha256=MANAGED_SAM2_TRUSTED_SHA256,
            checksum_max_bytes=MANAGED_SAM2_CHECKSUM_MAX_BYTES,
            checksum_cache=_MANAGED_SAM2_CHECKSUM_CACHE,
            checksum_cache_lock=_MANAGED_SAM2_CHECKSUM_CACHE_LOCK,
            hash_file_sha256=_hash_file_sha256,
        )
    except _portal_sam2_checkpoint_security.Sam2CheckpointValidationError as exc:
        raise _PortalValidationReasonError(str(exc), reason=exc.reason) from exc.__cause__


def _resolve_managed_sam2_checkpoint_validation(path_value: str) -> ManagedSam2CheckpointValidationResult:
    return _portal_sam2_checkpoint_security._resolve_managed_sam2_checkpoint_validation(
        path_value,
        allowed_input_roots=ALLOWED_INPUT_ROOTS,
        trusted_roots=MANAGED_SAM2_TRUSTED_ROOTS,
        trusted_sha256=MANAGED_SAM2_TRUSTED_SHA256,
        checksum_max_bytes=MANAGED_SAM2_CHECKSUM_MAX_BYTES,
        checksum_cache=_MANAGED_SAM2_CHECKSUM_CACHE,
        checksum_cache_lock=_MANAGED_SAM2_CHECKSUM_CACHE_LOCK,
        repo_root=REPO_ROOT,
        hash_file_sha256=_hash_file_sha256,
    )


def _validate_managed_sam2_checkpoint_path(path_value: str) -> str:
    try:
        return _portal_sam2_checkpoint_security._validate_managed_sam2_checkpoint_path(
            path_value,
            allowed_input_roots=ALLOWED_INPUT_ROOTS,
            trusted_roots=MANAGED_SAM2_TRUSTED_ROOTS,
            trusted_sha256=MANAGED_SAM2_TRUSTED_SHA256,
            checksum_max_bytes=MANAGED_SAM2_CHECKSUM_MAX_BYTES,
            checksum_cache=_MANAGED_SAM2_CHECKSUM_CACHE,
            checksum_cache_lock=_MANAGED_SAM2_CHECKSUM_CACHE_LOCK,
            repo_root=REPO_ROOT,
            hash_file_sha256=_hash_file_sha256,
        )
    except _portal_sam2_checkpoint_security.Sam2CheckpointValidationError as exc:
        raise _PortalValidationReasonError(str(exc), reason=exc.reason) from exc.__cause__


LOG_TAIL_LIMIT = 2000
STATUS_LOG_LIMIT = 250
EVENT_QUEUE_MAXSIZE = 512
HEARTBEAT_SECONDS = 15
JOB_RETENTION_SECONDS = _env_int("TP_JOB_RETENTION_SECONDS", 3600, minimum=1)
CLEANUP_INTERVAL_SECONDS = _env_int(
    "TP_CLEANUP_INTERVAL_SECONDS",
    60,
    minimum=1,
)
JOB_CLEANUP_SCAN_LIMIT = _env_int("TP_JOB_CLEANUP_SCAN_LIMIT", 1000, minimum=1)
JOB_REQUEST_CLEANUP_MIN_INTERVAL_SECONDS = 30.0
JOB_LAST_EVENT_FLUSH_INTERVAL_SECONDS = 5.0
JOB_LOG_PERSIST_BATCH_SIZE = 25
JOB_LOG_PERSIST_FLUSH_INTERVAL_SECONDS = 1.0
JOB_PROGRESS_PERSIST_FLUSH_INTERVAL_SECONDS = 1.0
CANCEL_GRACE_SECONDS = _env_float(
    "TP_CANCEL_GRACE_SECONDS",
    5.0,
    minimum=0.1,
)
JOB_LIST_LIMIT = _env_int("TP_JOB_LIST_LIMIT", 200, minimum=1)
MAX_INDEXED_ARTIFACTS = configured_max_indexed_artifacts()
# Keep fingerprinting inexpensive by default. Up to MAX_INDEXED_ARTIFACTS files
# are hashed per job (off the event loop via asyncio.to_thread); deployments
# that need copy-friendly hashes for larger artifacts can opt in via the env
# override.
ARTIFACT_FINGERPRINT_MAX_BYTES = _env_int(
    "TP_ARTIFACT_FINGERPRINT_MAX_BYTES",
    8 * 1024 * 1024,
    minimum=1024,
)
_ARTIFACT_FINGERPRINT_CHUNK_BYTES = 1024 * 1024
ARTIFACT_PRESIGN_EXPIRES_SECONDS = min(
    300,
    max(60, _env_int("TP_ARTIFACT_PRESIGN_EXPIRES_SECONDS", 120, minimum=1)),
)
ARTIFACT_RETENTION_SECONDS = _env_int(
    "TP_ARTIFACT_RETENTION_SECONDS",
    JOB_RETENTION_SECONDS,
    minimum=1,
)
_ARTIFACT_LIFECYCLE_KEY = "lifecycle"
PROGRESS_RE = _execution_process.PROGRESS_RE
DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost",
    "http://localhost:3000",
    "http://127.0.0.1:8000",
]
ALLOWED_ORIGINS = _env_csv(
    "TP_ALLOWED_ORIGINS",
    DEFAULT_ALLOWED_ORIGINS,
)
TRUSTED_HOSTS = _env_csv(
    "TP_TRUSTED_HOSTS",
    ["localhost", "127.0.0.1", "::1", "testserver"],
)
ENABLE_TRUSTED_HOSTS = _env_bool("TP_ENABLE_TRUSTED_HOSTS", True)
API_KEY_HEADER = os.getenv("TP_API_KEY_HEADER", "x-api-key").strip().lower() or "x-api-key"
API_KEY_SECRET = os.getenv("TP_API_KEY", "").strip()
ENFORCE_JOB_API_KEY = _env_bool("TP_ENFORCE_JOB_API_KEY", True)
ALLOW_SSE_QUERY_API_KEY = _env_bool("TP_ALLOW_SSE_QUERY_API_KEY", False)
TRUST_X_FORWARDED_FOR = _env_bool("TP_TRUST_X_FORWARDED_FOR", False)
TRUSTED_PROXY_IPS = set(_env_csv("TP_TRUSTED_PROXY_IPS", []))
MAX_REQUEST_BYTES = _env_int("TP_MAX_REQUEST_BYTES", 1024 * 1024, minimum=1024)
MAX_UPLOAD_REQUEST_BYTES = _env_int("TP_PORTAL_MAX_UPLOAD_REQUEST_BYTES", MAX_REQUEST_BYTES, minimum=1024)
PORTAL_UPLOAD_MAX_FILES = _env_int("TP_PORTAL_UPLOAD_MAX_FILES", 256, minimum=1)
PORTAL_UPLOAD_MAX_FIELDS = _env_int("TP_PORTAL_UPLOAD_MAX_FIELDS", 32, minimum=1)
PORTAL_UPLOAD_MAX_PART_BYTES = _env_int("TP_PORTAL_UPLOAD_MAX_PART_BYTES", MAX_UPLOAD_REQUEST_BYTES, minimum=1024)
# Upper bound on one multipart part's header block. The email parser used for part
# headers is super-linear (and can recurse without bound) on adversarial input, so
# oversized header blocks are rejected before they reach it.
PORTAL_UPLOAD_MAX_PART_HEADER_BYTES = 16 * 1024
RATE_LIMIT_PER_MINUTE = _env_int("TP_RATE_LIMIT_PER_MINUTE", 60, minimum=0)
MAX_CONCURRENT_JOBS = _env_int("TP_MAX_CONCURRENT_JOBS", 4, minimum=1)
PILOT_CONTROL_PLANE_ENABLED = _env_bool("TP_PILOT_CONTROL_PLANE_ENABLED", False)
PILOT_TENANT_HEADER = os.getenv("TP_PILOT_TENANT_HEADER", "x-tp-tenant-id").strip().lower() or "x-tp-tenant-id"
PILOT_ALLOWED_TENANTS = set(_env_csv("TP_PILOT_ALLOWED_TENANTS", []))
FRONTDOOR_IDENTITY_SECRET = os.getenv("TP_FRONTDOOR_IDENTITY_SECRET", "").strip()
PILOT_ACTOR_TENANTS_JSON = os.getenv("TP_PILOT_ACTOR_TENANTS_JSON", "{}")
PILOT_ALLOWED_PIPELINES = set(_env_csv("TP_PILOT_ALLOWED_PIPELINES", ["lux-depth-v3"]))
PILOT_MAX_ACTIVE_JOBS_PER_TENANT = _env_int("TP_PILOT_MAX_ACTIVE_JOBS_PER_TENANT", 0, minimum=0)
PILOT_TENANT_WORKSPACE_ROOT = Path(
    os.getenv("TP_PILOT_TENANT_WORKSPACE_ROOT", str(Path(tempfile.gettempdir()) / "tp-pilot-tenants" / "workspaces"))
)
PILOT_TENANT_CAS_ROOT = Path(
    os.getenv("TP_PILOT_TENANT_CAS_ROOT", str(Path(tempfile.gettempdir()) / "tp-pilot-tenants" / "cas"))
)
RATE_LIMIT_WINDOW_SECONDS = 60.0
# Default Retry-After (seconds) returned when the job-admission concurrency cap
# (MAX_CONCURRENT_JOBS) rejects a request. Not tied to a deterministic schedule
# because jobs free their slot when they finish, so this is a conservative
# best-effort hint rather than a precise reset.
JOB_ADMISSION_RETRY_AFTER_SECONDS = 5
# Broker-mediated dispatch (Phases 2.A through 2.D + 2.E cleanup). The
# orchestrator enqueues onto the QueueBroker and an in-process WorkerRunner
# pool consumes leases; cancellation flows through ``broker.cancel`` and
# expired leases are reconciled into ``state=worker_lost`` via the periodic
# reclaim sweep. Phase 2.E removed the legacy in-band
# ``asyncio.create_task(_run_job(...))`` opt-out
# (``TP_ORCHESTRATOR_USE_QUEUE_BROKER=0``); broker dispatch is now the only
# execution path.


def _worker_env_float(canonical: str, legacy: str, default: float, *, minimum: float) -> float:
    """Read a worker tunable that accepts both ``TP_WORKER_*`` and the legacy
    ``TP_ORCHESTRATOR_WORKER_*`` env names introduced in Phase 2.C.

    Phase 2.D unifies the names: ``TP_WORKER_*`` (matching
    ``worker.py``'s ``_config_from_env``) is the canonical surface, and
    the legacy ``TP_ORCHESTRATOR_WORKER_*`` form is honored as a
    fallback so existing deployments do not have to flip env vars
    twice. The canonical name wins when both are set.
    """
    if os.getenv(canonical) is not None:
        return _env_float(canonical, default, minimum=minimum)
    return _env_float(legacy, default, minimum=minimum)


# Per-worker lease + heartbeat tunables. Defaults intentionally generous so
# the in-process worker pool never reclaims its own jobs under realistic
# single-process load; production multi-host deployments tighten these via env.
WORKER_LEASE_SECONDS = _worker_env_float("TP_WORKER_LEASE_SECONDS", "TP_ORCHESTRATOR_WORKER_LEASE_SECONDS", 300.0, minimum=1.0)
WORKER_HEARTBEAT_INTERVAL_SECONDS = _worker_env_float(
    "TP_WORKER_HEARTBEAT_SECONDS", "TP_ORCHESTRATOR_WORKER_HEARTBEAT_SECONDS", 30.0, minimum=0.1
)
WORKER_POLL_INTERVAL_SECONDS = _worker_env_float(
    "TP_WORKER_POLL_SECONDS", "TP_ORCHESTRATOR_WORKER_POLL_SECONDS", 0.05, minimum=0.001
)
ORCHESTRATOR_IN_PROCESS_WORKERS_ENABLED = _env_bool("TP_ORCHESTRATOR_IN_PROCESS_WORKERS_ENABLED", True)
# Grace period the lifespan shutdown waits for the worker pool to drain
# cleanly before escalating to ``task.cancel()``. Bounded so a stuck
# executor cannot block the broker / repository close paths.
WORKER_SHUTDOWN_GRACE_SECONDS = _env_float("TP_ORCHESTRATOR_WORKER_SHUTDOWN_GRACE_SECONDS", 5.0, minimum=0.1)
# Phase 2.D - broker reclaim reconciler. Periodically calls
# ``broker.reclaim_expired_leases(now=server_time())`` so any lease whose
# heartbeat fell behind (worker died, event-loop blocked, multi-host fleet
# lost a node) gets the dispatch payload reclaimed; the orchestrator then
# transitions the in-process ``Job`` and the repository row to
# ``worker_lost`` with ``error.retriable=True`` and publishes the terminal
# ``done`` event so SSE late-clients see closure. Interval is bounded
# below to keep test runs fast and above to keep production overhead small.
RECLAIM_SWEEP_INTERVAL_SECONDS = _env_float("TP_ORCHESTRATOR_RECLAIM_SWEEP_INTERVAL_SECONDS", 5.0, minimum=0.01)
WORKER_LOST_REASON_RECLAIMED = "worker_lost_via_lease_reclaim"
DEFAULT_ALLOWED_PATH_ROOTS = _default_allowed_path_roots()
ALLOWED_INPUT_ROOTS = _env_path_roots(
    "TP_ALLOWED_INPUT_ROOTS",
    DEFAULT_ALLOWED_PATH_ROOTS,
)
ALLOWED_OUTPUT_ROOTS = _env_path_roots(
    "TP_ALLOWED_OUTPUT_ROOTS",
    DEFAULT_ALLOWED_PATH_ROOTS,
)
ALLOWED_PATH_ROOTS = list(dict.fromkeys([*ALLOWED_INPUT_ROOTS, *ALLOWED_OUTPUT_ROOTS]))
FASTVLM_RUNTIME_ALLOWED_ROOTS = list(
    dict.fromkeys(
        [
            *ALLOWED_INPUT_ROOTS,
            Path(os.path.realpath(default_fastvlm_runtime_root())),
        ]
    )
)
MANAGED_SAM2_TRUSTED_ROOTS = [
    Path(os.path.realpath(REPO_ROOT / "models" / "sam2")),
    Path(os.path.realpath(REPO_ROOT / "checkpoints")),
]
MANAGED_SAM2_TRUSTED_SHA256 = frozenset(
    {
        "d0bb7f236400a49669ffdd1be617959a8b1d1065081789d7bbff88eded3a8071",
        "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b",
        "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
    }
)
MANAGED_SAM2_CHECKSUM_MAX_BYTES = _env_int(
    "TP_MANAGED_SAM2_CHECKSUM_MAX_BYTES",
    1024 * 1024 * 1024,
    minimum=1024,
)
PORTAL_UPLOAD_ROOT = Path(
    os.getenv("TP_PORTAL_UPLOAD_ROOT", str(Path(tempfile.gettempdir()) / "transformation-portal" / "uploads"))
).expanduser()
PORTAL_UPLOAD_TTL_SECONDS = _env_int("TP_PORTAL_UPLOAD_TTL_SECONDS", 24 * 60 * 60, minimum=1)


def _allowed_roots_for_scope(scope: str) -> List[Path]:
    if scope == PATH_SCOPE_INPUT:
        return ALLOWED_INPUT_ROOTS
    if scope == PATH_SCOPE_OUTPUT:
        return ALLOWED_OUTPUT_ROOTS
    return ALLOWED_PATH_ROOTS


def _repo_top_level_entries() -> set[str]:
    try:
        return {entry.name for entry in REPO_ROOT.iterdir()}
    except OSError:
        return set()


def _is_single_leading_slash_path(raw_value: str) -> bool:
    return raw_value.startswith("/") and not raw_value.startswith("//")


def _is_valid_allowed_absolute_path(path_value: str, allowed_roots: List[Path]) -> bool:
    raw = str(path_value or "").strip()
    if not raw:
        return False
    try:
        if not Path(raw).is_absolute():
            return False
    except (OSError, RuntimeError, ValueError):
        return False
    try:
        _resolve_allowed_request_path(raw, allowed_roots)
    except ValueError:
        return False
    return True


def _normalize_repo_relative_display_path(raw_value: str, resolved_path: Path) -> str:
    raw = str(raw_value or "").strip()
    try:
        if Path(raw).is_absolute():
            return str(resolved_path)
    except (OSError, RuntimeError, ValueError):
        return str(resolved_path)

    repo_real = Path(os.path.realpath(REPO_ROOT))
    try:
        relative = resolved_path.relative_to(repo_real).as_posix()
    except ValueError:
        return str(resolved_path)
    return "." if not relative else f"./{relative}"


def _attempt_repo_local_path_repair(
    path_value: str,
    *,
    allowed_roots: List[Path],
    repo_entries: set[str],
) -> tuple[Optional[str], Optional[str]]:
    raw = str(path_value or "").strip()
    if not _is_single_leading_slash_path(raw):
        return None, None
    if _is_valid_allowed_absolute_path(raw, allowed_roots):
        return None, None

    candidate = raw[1:]
    if not candidate:
        return None, None

    segments = candidate.split("/")
    if segments and segments[-1] == "":
        segments = segments[:-1]
    if not segments:
        return None, None
    if any(segment in {".", ".."} for segment in segments):
        return None, PATH_SHORTHAND_TRAVERSAL_DISALLOWED_CODE
    if any(not segment for segment in segments):
        return None, None
    if segments[0] not in repo_entries:
        return None, None
    return "./" + "/".join(segments), None


def _normalize_operator_payload_paths(
    pipeline: str,
    args: Dict[str, Any],
) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    if pipeline not in ALLOWED_PIPELINES:
        return dict(args or {}), [], []

    normalized_args = dict(args or {})
    warnings: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    repo_entries = _repo_top_level_entries()

    for canonical_field, aliases, scope in PATH_FIELD_SPECS:
        raw_value = _pick(normalized_args, *aliases, default=None)
        text = str(raw_value or "").strip()
        if not text or text.startswith("~") or "\x00" in text:
            continue

        repaired, error_code = _attempt_repo_local_path_repair(
            text,
            allowed_roots=_allowed_roots_for_scope(scope),
            repo_entries=repo_entries,
        )
        if error_code == PATH_SHORTHAND_TRAVERSAL_DISALLOWED_CODE:
            errors.append(
                _portal_issue(
                    canonical_field,
                    PATH_SHORTHAND_TRAVERSAL_DISALLOWED_CODE,
                    f"{canonical_field} cannot use repo-local shorthand with '.' or '..' segments.",
                    suggestion="Use a direct workspace-relative path without traversal segments.",
                )
            )
            continue
        if not repaired:
            continue

        for alias in aliases:
            if alias in normalized_args:
                normalized_args[alias] = repaired
        warnings.append(
            _portal_issue(
                canonical_field,
                REPO_LOCAL_PATH_REPAIRED_CODE,
                f"{canonical_field} was normalized to a workspace-relative path.",
                suggestion="The portal repaired repo-local leading-slash shorthand to canonical ./... form.",
            )
        )

    return normalized_args, warnings, errors


ENABLE_API_DOCS = _env_bool("TP_ENABLE_API_DOCS", False)
READY_VERBOSE = _env_bool("TP_READY_VERBOSE", False)
DEFAULT_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "font-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self';"
)
PORTAL_VIDEO_CACHE_CONTROL = "public, max-age=86400"
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Permitted-Cross-Domain-Policies": "none",
    "Content-Security-Policy": os.getenv("TP_CSP", DEFAULT_CSP).strip() or DEFAULT_CSP,
}

PRESET_CATALOG: Dict[str, List[Dict[str, Any]]] = {
    "lux-depth-v3": [
        {
            "name": "premium",
            "label": "premium (Stable)",
            "stability": "stable",
            "description": "Balanced production quality preset",
            "is_research": False,
            "recommended_args": {
                "quality_tier": "premium",
                "depth_backend": "da3",
                "model_key": "da3-metric",
                "enable_segmentation": True,
                "segmentation_backend": "efficientsam",
                "strict_segmentation": True,
                "materials_v3": True,
                "pbr": True,
                "output_bit_depth": 16,
                "emit_run_card": True,
                "run_card_version": "v1",
                "run_card_include_proofs": False,
                "enable_v2": False,
                "enable_reconstruction": False,
            },
            "advanced_sections": [],
        },
        {
            "name": "default",
            "label": "default (Canary)",
            "stability": "canary",
            "description": "Canary preset for iterative validation",
            "is_research": False,
            "recommended_args": {
                "quality_tier": "standard",
                "depth_backend": "da3",
                "model_key": "da3-metric",
                "enable_segmentation": False,
                "segmentation_backend": "stub",
                "strict_segmentation": False,
                "materials_v3": False,
                "pbr": False,
                "output_bit_depth": 16,
                "emit_run_card": True,
                "run_card_version": "v1",
                "run_card_include_proofs": False,
                "enable_v2": False,
                "enable_reconstruction": False,
            },
            "advanced_sections": ["advanced"],
        },
        {
            "name": "depth-anything-v3.1-research-m4",
            "label": "v3.1-m4 (Experimental)",
            "stability": "experimental",
            "description": "Research-only preset" " requiring non-commercial" " acknowledgments",
            "is_research": True,
            "recommended_args": {
                "quality_tier": "apex",
                "depth_backend": "da3",
                "model_key": "da3-research",
                "enable_segmentation": True,
                "segmentation_backend": "sam2",
                "strict_segmentation": True,
                "materials_v3": True,
                "pbr": True,
                "output_bit_depth": 16,
                "emit_run_card": True,
                "run_card_version": "v2",
                "run_card_include_proofs": False,
                "enable_v2": True,
                "v2_preset": "default",
                "enable_reconstruction": False,
            },
            "advanced_sections": ["governance", "advanced"],
        },
        {
            "name": "depth-pro-research-m4",
            "label": "Depth Pro research (Experimental)",
            "stability": "experimental",
            "description": "Depth Pro research-only preset requiring non-commercial and Apple acknowledgments",
            "is_research": True,
            "recommended_args": {
                "quality_tier": "apex",
                "depth_backend": "depth_pro",
                "enable_segmentation": True,
                "segmentation_backend": "sam2",
                "strict_segmentation": True,
                "materials_v3": True,
                "pbr": True,
                "output_bit_depth": 16,
                "emit_run_card": True,
                "run_card_version": "v2",
                "run_card_include_proofs": False,
                "enable_v2": True,
                "v2_preset": "default",
                "enable_reconstruction": False,
            },
            "advanced_sections": ["governance", "advanced"],
        },
    ],
    "archive-gate-a": [
        {
            "name": "default",
            "label": "default (Stable)",
            "stability": "stable",
            "description": "Manifest and provenance assembly",
            "is_research": False,
            "recommended_args": {"dedup": True, "sign": True},
            "advanced_sections": [],
        }
    ],
    "archive-gate-b": [
        {
            "name": "default",
            "label": "default (Stable)",
            "stability": "stable",
            "description": "BagIt packaging and validation workflow",
            "is_research": False,
            "recommended_args": {"dedup": True, "sign": True},
            "advanced_sections": [],
        }
    ],
    "archive-gate-c": [
        {
            "name": "default",
            "label": "default (Stable)",
            "stability": "stable",
            "description": "METS/PROV/STAC export workflow",
            "is_research": False,
            "recommended_args": {"dedup": True, "sign": True},
            "advanced_sections": [],
        }
    ],
}


@dataclass
class Job:
    id: str
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    done_published_at: Optional[float] = None  # Set after 'done' event is published
    last_event_at: Optional[float] = None
    state: str = "queued"  # queued|running|succeeded|partial|failed|canceled|worker_lost
    progress: int = 0
    exit_code: Optional[int] = None
    request: Dict[str, Any] = dataclass_field(default_factory=dict)
    effective_request: Dict[str, Any] = dataclass_field(default_factory=dict)
    logs_tail: List[str] = dataclass_field(default_factory=list)
    artifacts: Dict[str, Any] = dataclass_field(default_factory=dict)
    artifact_lookup: Dict[str, Path] = dataclass_field(default_factory=dict)
    artifact_store_mirrored: bool = False
    artifact_store_backend: Optional[str] = None
    run_summary: Dict[str, Any] = dataclass_field(default_factory=dict)
    proc: Optional[asyncio.subprocess.Process] = None
    terminate_task: Optional[asyncio.Task[None]] = None
    cancel_requested: bool = False
    error: Optional[Dict[str, Any]] = None
    terminal_lock: asyncio.Lock = dataclass_field(default_factory=asyncio.Lock, repr=False, compare=False)

    def add_log(self, line: str, limit: int = LOG_TAIL_LIMIT) -> None:
        self.logs_tail.append(line)
        if len(self.logs_tail) > limit:
            self.logs_tail = self.logs_tail[-limit:]


class _JobRepositoryUnavailable(RuntimeError):
    """Raised when the selected durable job repository cannot be used."""


JOBS: Dict[str, Job] = {}
EVENT_SUBSCRIBERS: Dict[str, Dict[str, "asyncio.Queue[Dict[str, Any]]"]] = {}
RATE_LIMIT_BUCKETS: Dict[str, Deque[float]] = {}
JOB_ADMISSION_LOCK = asyncio.Lock()
_LAST_REQUEST_JOB_CLEANUP_AT = 0.0
_LAST_EVENT_PERSISTED_AT: Dict[str, float] = {}
ACTIVE_JOB_STATES = {"queued", "running"}
# Phase 2.D - terminal states a job can reach. ``worker_lost`` joins the
# existing terminal states so the broker-reclaim reconciler, the executor's
# terminal-state guard, and operator tooling all agree on what "done"
# means.
_TERMINAL_JOB_STATES = {"succeeded", "partial", "failed", "canceled", "worker_lost"}
# States a job can be in without its runner ever having been launched. Paired
# with a missing ``started_at`` they mean the job has produced no files.
_UNLAUNCHED_JOB_STATES = frozenset({"queued", "canceled", "worker_lost"})
JOB_RUN_SUMMARY_MAX_BYTES = 1024 * 1024


def _repository_unavailable_response(*, details: Optional[Dict[str, Any]] = None) -> JSONResponse:
    return _error_response(
        503,
        code="JOB_REPOSITORY_UNAVAILABLE",
        message="job repository unavailable",
        details=details or {},
        retriable=True,
    )


def _job_repository() -> JobRepository:
    from transformation_portal.orchestrator.photographic_admission import current_review_lease

    lease = current_review_lease.get()
    if lease is not None and lease.cost.native_resource_qualification is not None:
        from transformation_portal.orchestrator.storage.postgres import PostgresJobRepository

        if lease.released or type(lease.native_job_repository) is not PostgresJobRepository:
            raise RuntimeError("Qualified native job authority is unavailable")
        return lease.native_job_repository
    return _configured_job_repository()


def _configured_job_repository() -> JobRepository:
    repo = getattr(app.state, "job_repository", None)
    if repo is not None:
        return repo
    if bool(getattr(app.state, "job_repository_unavailable", False)):
        raise _JobRepositoryUnavailable("cached repository construction failure")
    try:
        repo = get_job_repository()
    except Exception as exc:  # noqa: BLE001 - callers return a redacted 503
        app.state.job_repository_unavailable = True
        raise _JobRepositoryUnavailable("job repository construction failed") from exc
    app.state.job_repository = repo
    app.state.job_repository_unavailable = False
    return repo


def get_operational_record_store() -> "PostgresOperationalRecordStore":
    """Keep qualified canonical reads on the admitted durable authority."""
    from transformation_portal.orchestrator.photographic_admission import current_review_lease
    from transformation_portal.orchestrator.storage.operational import PostgresOperationalRecordStore

    lease = current_review_lease.get()
    if lease is not None and lease.cost.native_resource_qualification is not None:
        if lease.released or type(lease.native_operational_store) is not PostgresOperationalRecordStore:
            raise RuntimeError("Qualified native canonical authority is unavailable")
        return lease.native_operational_store
    return _configured_operational_record_store()


def _job_event_store() -> JobEventStore:
    return get_job_event_store()


def _pilot_tenant_policy() -> TenantPolicy:
    return TenantPolicy(allowed_node_types=set(PILOT_ALLOWED_PIPELINES))


def _pilot_tenant_manager() -> TenantManager:
    global _PILOT_TENANT_MANAGER
    if _PILOT_TENANT_MANAGER is None:
        _PILOT_TENANT_MANAGER = TenantManager(
            workspace_root=PILOT_TENANT_WORKSPACE_ROOT,
            cas_root=PILOT_TENANT_CAS_ROOT,
            default_policy=_pilot_tenant_policy(),
        )
    return _PILOT_TENANT_MANAGER


def _job_tenant_id(job: Job) -> Optional[str]:
    effective_request = job.effective_request if isinstance(job.effective_request, dict) else {}
    tenant_id = effective_request.get("tenant_id")
    if isinstance(tenant_id, str) and tenant_id.strip():
        return tenant_id.strip()
    return None


def _record_tenant_id(record: JobRecord) -> Optional[str]:
    effective_request = record.effective_request if isinstance(record.effective_request, dict) else {}
    tenant_id = effective_request.get("tenant_id")
    if isinstance(tenant_id, str) and tenant_id.strip():
        return tenant_id.strip()
    return None


def _artifact_storage_job_id(job: Job) -> str:
    tenant_id = _job_tenant_id(job)
    if tenant_id:
        return f"{tenant_id}__{job.id}"
    return job.id


def _pilot_actor_summary(actor: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    if not isinstance(actor, Mapping):
        return {}
    summary: Dict[str, Any] = {}
    for key in ("username", "role", "accessEmail"):
        value = actor.get(key)
        if isinstance(value, str) and value.strip():
            summary[key] = value.strip().lower()
    return summary


def _pilot_request_context(request: Optional[Request] = None) -> Dict[str, Any]:
    if request is None:
        return {}
    trace_context = getattr(request.state, "trace_context", None)
    context: Dict[str, Any] = {
        "method": request.method,
        "path": request.url.path,
    }
    if trace_context is not None:
        context["trace_id"] = trace_context.trace_id
    return context


async def _record_pilot_audit(
    *,
    action: str,
    decision: str,
    tenant_id: Optional[str] = None,
    job_id: Optional[str] = None,
    actor: Optional[Mapping[str, Any]] = None,
    request: Optional[Request] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> Optional[JSONResponse]:
    if not PILOT_CONTROL_PLANE_ENABLED:
        return None
    try:
        from transformation_portal.orchestrator.photographic_admission import current_review_lease

        lease = current_review_lease.get()
        store = (
            get_operational_record_store()
            if lease is not None
            and lease.cost.native_resource_qualification is not None
            and (lease.native_operational_store is not None or _uses_dispatch_authority())
            else get_operational_audit_store()
        )
        await store.append(
            OperationalAuditRecord(
                created_at=_now(),
                action=action,
                decision=decision,
                tenant_id=tenant_id,
                job_id=job_id,
                actor=_pilot_actor_summary(actor),
                request_context=_pilot_request_context(request),
                details=dict(details or {}),
            )
        )
    except Exception:  # noqa: BLE001 - pilot mode must not mutate without audit
        LOGGER.exception("pilot operational audit unavailable for action=%s", action)
        return _error_response(
            503,
            code="AUDIT_UNAVAILABLE",
            message="operational audit log unavailable",
            details={"action": action},
            retriable=True,
        )
    return None


async def _pilot_tenant_error(
    *,
    action: str,
    reason: str,
    request: Optional[Request],
    tenant_id: Optional[str] = None,
    status_code: int = 400,
    field: Optional[str] = None,
) -> JSONResponse:
    audit_response = await _record_pilot_audit(
        action="tenant_admission",
        decision="rejected",
        tenant_id=tenant_id,
        actor=getattr(request.state, "verified_frontdoor_actor", None) if request is not None else None,
        request=request,
        details={"action": action, "reason": reason},
    )
    if audit_response is not None:
        return audit_response
    return _error_response(
        status_code,
        code=_http_status_error_code(status_code),
        message="tenant admission failed",
        details={"field": field or PILOT_TENANT_HEADER, "reason": reason},
    )


def _pilot_identity_memberships() -> Dict[str, str]:
    if (
        len(FRONTDOOR_IDENTITY_SECRET.encode("utf-8")) < 32
        or FRONTDOOR_IDENTITY_SECRET == API_KEY_SECRET
        or not API_KEY_SECRET
    ):
        raise IdentityConfigurationError("invalid dedicated frontdoor identity secret or API key")
    return parse_actor_tenants(PILOT_ACTOR_TENANTS_JSON)


def _pilot_identity_configuration_error() -> JSONResponse:
    return _error_response(
        503,
        code="AUTH_CONFIGURATION_ERROR",
        message="tenant identity configuration unavailable",
        details={"env": "TP_API_KEY/TP_FRONTDOOR_IDENTITY_SECRET/TP_PILOT_ACTOR_TENANTS_JSON"},
    )


async def _pilot_tenant_from_request(
    request: Optional[Request],
    *,
    action: str,
    materialize: bool = True,
) -> Tuple[Optional[TenantContext], Optional[JSONResponse]]:
    if not PILOT_CONTROL_PLANE_ENABLED:
        return None, None
    try:
        memberships = _pilot_identity_memberships()
        actor = _verified_frontdoor_actor(request)
    except IdentityConfigurationError:
        return None, _pilot_identity_configuration_error()
    except IdentityAssertionError:
        return None, await _pilot_tenant_error(
            action=action, reason="authenticated_actor_required", request=request, status_code=401
        )
    tenant_id = memberships.get(actor["accessEmail"])
    if tenant_id is None:
        return None, await _pilot_tenant_error(
            action=action, reason="actor_tenant_not_allowed", request=request, status_code=403
        )
    # A legacy selector is never authority. Reject direct conflicting selectors;
    # the frontdoor strips all browser-provided selectors before forwarding.
    selected_tenant = str(request.headers.get(PILOT_TENANT_HEADER) or "").strip() if request is not None else ""
    if selected_tenant and selected_tenant != tenant_id:
        return None, await _pilot_tenant_error(action=action, reason="tenant_actor_mismatch", request=request, status_code=403)
    if PILOT_ALLOWED_TENANTS and tenant_id not in PILOT_ALLOWED_TENANTS:
        return None, await _pilot_tenant_error(
            action=action, reason="tenant_not_allowed", request=request, tenant_id=tenant_id, status_code=403
        )

    try:
        manager = _pilot_tenant_manager() if materialize else _PILOT_TENANT_MANAGER
        tenant = manager.get_tenant(tenant_id) if manager is not None else None
        if tenant is None:
            if materialize:
                assert manager is not None
                tenant = manager.create_tenant(tenant_id, policy=_pilot_tenant_policy())
            else:
                # Verified read scope does not provision mutable storage.
                tenant = TenantContext(
                    tenant_id=tenant_id,
                    workspace_root=PILOT_TENANT_WORKSPACE_ROOT,
                    cas_root=PILOT_TENANT_CAS_ROOT,
                )
    except TenantError:
        return None, await _pilot_tenant_error(
            action=action,
            reason="invalid_tenant_id",
            request=request,
            tenant_id=None,
        )

    return tenant, None


async def _pilot_enforce_pipeline(
    tenant: Optional[TenantContext],
    *,
    pipeline: str,
    action: str,
    request: Optional[Request],
    materialize: bool = True,
) -> Optional[JSONResponse]:
    if tenant is None or not PILOT_CONTROL_PLANE_ENABLED:
        return None
    try:
        if materialize:
            _pilot_tenant_manager().enforce_node_type(tenant.tenant_id, pipeline)
        else:
            policy = _PILOT_TENANT_MANAGER.get_policy(tenant.tenant_id) if _PILOT_TENANT_MANAGER is not None else None
            if policy is None:
                policy = _pilot_tenant_policy()
            if policy.allowed_node_types and pipeline not in policy.allowed_node_types:
                raise TenantError(f"Node type not allowed for tenant {tenant.tenant_id}: {pipeline}")
    except TenantError:
        return await _pilot_tenant_error(
            action=action,
            reason="pipeline_not_allowed",
            request=request,
            tenant_id=tenant.tenant_id,
            status_code=403,
        )
    return None


async def _pilot_enforce_job_tenant(
    tenant: Optional[TenantContext],
    job: Job,
    *,
    action: str,
    request: Optional[Request] = None,
) -> Optional[JSONResponse]:
    if tenant is None or not PILOT_CONTROL_PLANE_ENABLED:
        return None
    if _job_tenant_id(job) == tenant.tenant_id:
        return None
    audit_response = await _record_pilot_audit(
        action="tenant_admission",
        decision="rejected",
        tenant_id=tenant.tenant_id,
        job_id=job.id,
        request=request,
        details={"action": action, "reason": "tenant_job_mismatch"},
    )
    if audit_response is not None:
        return audit_response
    return _error_response(
        404,
        code="NOT_FOUND",
        message="job not found",
        details={"job_id": job.id},
    )


def _pilot_tenant_fs_guard(tenant: TenantContext) -> TenantAwareFSGuard:
    guard = TenantAwareFSGuard(_pilot_tenant_manager())
    guard.set_tenant(tenant)
    return guard


async def _pilot_enforce_request_paths(
    tenant: Optional[TenantContext],
    payload: Mapping[str, Any],
    *,
    action: str,
    request: Optional[Request],
) -> Optional[JSONResponse]:
    """Reject cross-tenant data paths before preview can inspect their content."""
    if tenant is None or not PILOT_CONTROL_PLANE_ENABLED:
        return None
    args = payload.get("args")
    if not isinstance(args, Mapping):
        return None
    runtime_roots = {
        "sam2_checkpoint_path": MANAGED_SAM2_TRUSTED_ROOTS,
        "fastvlm_python_executable": [default_fastvlm_runtime_root()],
        "fastvlm_mlx_vlm_dir": [default_fastvlm_runtime_root()],
        "vlm_captioning_model": [default_fastvlm_runtime_root()],
    }
    if (
        payload.get("pipeline") == "archive-gate-a"
        and str(_pick(args, "archive_command", "archiveCommand", default="") or "").strip() == "rights-apply"
    ):
        runtime_roots["policy_yaml"] = [ARCHIVE_RIGHTS_POLICY_ROOT]
    # Resolve only configured bases; resolving the tenant namespace itself
    # could authorize a substituted tenant-directory symlink.
    tenant_roots = [
        base / tenant.tenant_id
        for configured in (tenant.workspace_root, tenant.cas_root)
        for base in (configured.absolute(), configured.resolve())
    ]
    path_specs = (
        *PATH_FIELD_SPECS,
        ("vlm_captioning_model", ("vlm_captioning_model", "vlmCaptioningModel"), PATH_SCOPE_INPUT),
    )
    for field, aliases, _scope in path_specs:
        for alias in aliases:
            value = args.get(alias)
            if value is None:
                continue
            if not isinstance(value, str):
                return await _pilot_tenant_error(
                    action=action,
                    reason="invalid_request",
                    request=request,
                    tenant_id=tenant.tenant_id,
                    status_code=400,
                    field=field,
                )
            if not value.strip():
                continue
            if field == "vlm_captioning_model" and value.strip().lower() in ALLOWED_VLM_CAPTIONING_MODEL_ROLES:
                continue
            try:
                raw = value.strip()
                parts = (raw.replace(os.altsep, os.sep) if os.altsep else raw).split(os.sep)
                if raw.startswith("~") or "\x00" in raw or ".." in parts:
                    raise TenantError("invalid tenant path syntax")
                # abspath is lexical. Admit a separator-bounded namespace
                # before constructing/resolving any user-controlled Path.
                candidate = os.path.abspath(os.path.join(os.fspath(REPO_ROOT), raw))
                shared_roots = runtime_roots.get(field, [])
                allowed_roots = [
                    *tenant_roots,
                    *(base for root in shared_roots for base in (root.absolute(), resolve_rejecting_symlink_loops(root))),
                ]
                for root in allowed_roots:
                    root_text = os.path.abspath(root)
                    prefix = root_text if root_text.endswith(os.sep) else root_text + os.sep
                    if candidate == root_text:
                        # An exact match uses the configured root itself.
                        path = root
                    elif candidate.startswith(prefix):
                        path = Path(candidate)
                    else:
                        continue
                    resolved = resolve_rejecting_symlink_loops(path)
                    # Shared selectors retain downstream provenance checks.
                    # Keep the admitted lexical path for tenant validation;
                    # passing only its target would erase namespace escapes.
                    if not any(resolved.is_relative_to(resolve_rejecting_symlink_loops(shared)) for shared in shared_roots):
                        TenantManager.enforce_tenant_access(tenant, path)
                    break
                else:
                    raise TenantError("tenant path outside authorized roots")
            except (TenantError, OSError, RuntimeError, ValueError):
                return await _pilot_tenant_error(
                    action=action,
                    reason="tenant_path_outside_workspace",
                    request=request,
                    tenant_id=tenant.tenant_id,
                    status_code=403,
                    field=field,
                )
    return None


def _pilot_enforce_dispatch_filesystem_tenant(
    tenant: Optional[TenantContext],
    filesystem: DispatchFilesystemPreflight,
    *,
    pipeline: str,
) -> None:
    if tenant is None or not PILOT_CONTROL_PLANE_ENABLED:
        return
    guard = _pilot_tenant_fs_guard(tenant)
    for field, path in (
        ("input_dir", filesystem.input_dir),
        ("output_dir", filesystem.output_dir),
    ):
        if path is None:
            continue
        try:
            guard.enforce_path(path)
        except TenantError:
            raise JobPreflightError(
                "tenant_path_outside_workspace",
                field=field,
                message="Tenant dispatch paths must stay within the tenant workspace or CAS root.",
                status_code=403,
                extra={"pipeline": pipeline, "tenant_id": tenant.tenant_id},
            ) from None


async def _pilot_active_job_count_for_tenant(repo: JobRepository, tenant_id: str) -> int:
    records, _total = await repo.list(limit=None)
    return sum(1 for record in records if record.state in ACTIVE_JOB_STATES and _record_tenant_id(record) == tenant_id)


def _record_from_job(job: Job) -> JobRecord:
    return JobRecord(
        id=job.id,
        created_at=job.created_at,
        state=job.state,
        progress=job.progress,
        started_at=job.started_at,
        finished_at=job.finished_at,
        done_published_at=job.done_published_at,
        last_event_at=job.last_event_at,
        exit_code=job.exit_code,
        cancel_requested=job.cancel_requested,
        request=dict(job.request),
        effective_request=dict(job.effective_request),
        logs_tail=list(job.logs_tail),
        artifacts=dict(job.artifacts),
        artifact_lookup=dict(job.artifact_lookup),
        run_summary=dict(job.run_summary),
        error=None if job.error is None else dict(job.error),
    )


def _job_from_record(record: JobRecord) -> Job:
    artifacts = dict(record.artifacts)
    lifecycle = artifacts.get(_ARTIFACT_LIFECYCLE_KEY) if isinstance(artifacts, dict) else None
    lifecycle = lifecycle if isinstance(lifecycle, dict) else {}
    return Job(
        id=record.id,
        created_at=record.created_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
        done_published_at=record.done_published_at,
        last_event_at=record.last_event_at,
        state=record.state,
        progress=record.progress,
        exit_code=record.exit_code,
        request=dict(record.request),
        effective_request=dict(record.effective_request),
        logs_tail=list(record.logs_tail),
        artifacts=artifacts,
        artifact_lookup=dict(record.artifact_lookup),
        artifact_store_mirrored=lifecycle.get("mirror_status") == "mirrored" and not lifecycle.get("deleted_at"),
        artifact_store_backend=(
            str(lifecycle["artifact_store_backend"]) if lifecycle.get("artifact_store_backend") is not None else None
        ),
        run_summary=dict(record.run_summary),
        cancel_requested=record.cancel_requested,
        error=None if record.error is None else dict(record.error),
    )


def _has_durable_artifact_inventory(job: Job) -> bool:
    if job.artifact_lookup:
        return True
    if not isinstance(job.artifacts, dict):
        return False
    items = job.artifacts.get("items")
    return isinstance(items, list) and bool(items)


def _has_authoritative_durable_artifact_tombstone(job: Job) -> bool:
    if not isinstance(job.artifacts, dict):
        return False
    lifecycle = job.artifacts.get(_ARTIFACT_LIFECYCLE_KEY)
    if not isinstance(lifecycle, dict):
        return False
    deletion_status = str(lifecycle.get("deletion_status") or "").strip().lower()
    return bool(lifecycle.get("deleted_at")) or deletion_status == "deleted"


def _has_durable_artifact_metadata(job: Job) -> bool:
    return _has_durable_artifact_inventory(job) or _has_authoritative_durable_artifact_tombstone(job)


def _merge_durable_artifact_lifecycle(cached: Job, durable: Job) -> bool:
    if not isinstance(cached.artifacts, dict):
        return False
    if not cached.artifact_lookup and not cached.artifacts.get("items"):
        return False
    if not isinstance(durable.artifacts, dict):
        return False
    lifecycle = durable.artifacts.get(_ARTIFACT_LIFECYCLE_KEY)
    if not isinstance(lifecycle, dict):
        return False
    merged = dict(cached.artifacts)
    merged[_ARTIFACT_LIFECYCLE_KEY] = dict(lifecycle)
    cached.artifacts = merged
    if durable.artifact_store_mirrored:
        cached.artifact_store_mirrored = True
    if durable.artifact_store_backend:
        cached.artifact_store_backend = durable.artifact_store_backend
    return True


def _uses_dispatch_authority() -> bool:
    return os.getenv("TP_ORCHESTRATOR_QUEUE_BACKEND", "memory").strip().lower() == "redis"


def _overlay_runtime_state(job: Job, cached: Optional[Job]) -> Job:
    if _uses_dispatch_authority():
        # Mutable runtime state cannot supersede a committed projection.
        if cached is not None:
            job.proc, job.terminate_task = cached.proc, cached.terminate_task
        return job
    if cached is None:
        return job
    cached_has_completion = cached.finished_at is not None or cached.done_published_at is not None
    durable_has_completion = job.finished_at is not None or job.done_published_at is not None
    cached_completion_pending = cached_has_completion and not durable_has_completion
    if cached.proc is not None and cached.proc.returncode is None and not cached_completion_pending:
        # While the subprocess is alive, the runtime object owns volatile
        # state/progress/log fields. Still refresh durable metadata that may
        # be advanced by non-runner paths such as artifact delete/retention.
        cached.artifacts = job.artifacts
        cached.artifact_lookup = job.artifact_lookup
        cached.artifact_store_mirrored = job.artifact_store_mirrored
        cached.artifact_store_backend = job.artifact_store_backend
        cached.run_summary = job.run_summary
        if job.cancel_requested:
            cached.cancel_requested = True
        if job.error is not None:
            cached.error = job.error
        if job.finished_at is not None or job.state in _TERMINAL_JOB_STATES:
            cached.started_at = job.started_at
            cached.finished_at = job.finished_at
            cached.done_published_at = job.done_published_at
            cached.last_event_at = job.last_event_at
            cached.state = job.state
            cached.progress = job.progress
            cached.exit_code = job.exit_code
        return cached
    cached_is_terminal = cached.finished_at is not None or cached.state in _TERMINAL_JOB_STATES
    durable_is_terminal = job.finished_at is not None or job.state in _TERMINAL_JOB_STATES
    if cached_completion_pending or (cached_is_terminal and not durable_is_terminal):
        # A terminal runtime cache means the local runner already finished,
        # but its final repository persist may have failed or lagged. Keep
        # the terminal view so list/detail do not regress to stale active
        # durable state; still accept durable artifact metadata from other
        # paths that may have advanced after completion.
        if _has_durable_artifact_metadata(job):
            cached.artifacts = job.artifacts
            cached.artifact_lookup = job.artifact_lookup
            cached.artifact_store_mirrored = job.artifact_store_mirrored
            cached.artifact_store_backend = job.artifact_store_backend
        else:
            _merge_durable_artifact_lifecycle(cached, job)
        if job.cancel_requested:
            cached.cancel_requested = True
        return cached
    proc = cached.proc
    terminate_task = cached.terminate_task
    cached_artifacts = cached.artifacts
    cached_artifact_lookup = cached.artifact_lookup
    cached_artifact_store_mirrored = cached.artifact_store_mirrored
    cached_artifact_store_backend = cached.artifact_store_backend
    cached.created_at = job.created_at
    cached.started_at = job.started_at
    cached.finished_at = job.finished_at
    cached.done_published_at = job.done_published_at
    cached.last_event_at = job.last_event_at
    cached.state = job.state
    cached.progress = job.progress
    cached.exit_code = job.exit_code
    cached.request = job.request
    cached.effective_request = job.effective_request
    cached.logs_tail = job.logs_tail
    if cached_is_terminal and not _has_durable_artifact_metadata(job):
        cached.artifacts = cached_artifacts
        cached.artifact_lookup = cached_artifact_lookup
        cached.artifact_store_mirrored = cached_artifact_store_mirrored
        cached.artifact_store_backend = cached_artifact_store_backend
        _merge_durable_artifact_lifecycle(cached, job)
    else:
        cached.artifacts = job.artifacts
        cached.artifact_lookup = job.artifact_lookup
        cached.artifact_store_mirrored = job.artifact_store_mirrored
        cached.artifact_store_backend = job.artifact_store_backend
    cached.run_summary = job.run_summary
    cached.cancel_requested = job.cancel_requested
    cached.error = job.error
    cached.proc = proc
    cached.terminate_task = terminate_task
    return cached


async def _load_job_record(job_id: str) -> Optional[JobRecord]:
    try:
        return await _job_repository().get(job_id)
    except _JobRepositoryUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - callers return a redacted 503
        raise _JobRepositoryUnavailable("job repository read failed") from exc


async def _load_job_view(job_id: str) -> Optional[Job]:
    record = await _load_job_record(job_id)
    if record is None:
        return None
    return _overlay_runtime_state(_job_from_record(record), JOBS.get(job_id))


def _cache_runtime_job(job: Job) -> Job:
    cached = JOBS.get(job.id)
    if cached is not None:
        job = _overlay_runtime_state(job, cached)
    JOBS[job.id] = job
    EVENT_SUBSCRIBERS.setdefault(job.id, {})
    return job


async def _persist_job_fields(job: Job, **fields: Any) -> Optional[JobRecord]:
    if current_dispatch_fence() is not None:
        # Dispatch state, requests and publication fields are controlled by
        # the operational transaction. Only telemetry remains best effort.
        fields = {key: value for key, value in fields.items() if key in {"progress", "logs_tail", "last_event_at"}}
    try:
        record = await _job_repository().update(job.id, **fields)
    except JobNotFoundError as exc:
        raise _JobRepositoryUnavailable("job repository record missing") from exc
    except _JobRepositoryUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - callers decide whether to fail closed
        raise _JobRepositoryUnavailable("job repository update failed") from exc
    return record


async def _persist_job_fields_best_effort(job: Job, context: str, **fields: Any) -> bool:
    try:
        await _persist_job_fields(job, **fields)
    except Exception:  # noqa: BLE001 - runner/event hot paths must not fail on persistence lag
        LOGGER.debug("job repository %s update skipped/failed for %s", context, job.id, exc_info=True)
        return False
    return True


async def _persist_job_state(job: Job) -> None:
    await _persist_job_fields(
        job,
        state=job.state,
        progress=job.progress,
        started_at=job.started_at,
        finished_at=job.finished_at,
        done_published_at=job.done_published_at,
        last_event_at=job.last_event_at,
        exit_code=job.exit_code,
        cancel_requested=job.cancel_requested,
        request=job.request,
        effective_request=job.effective_request,
        run_summary=job.run_summary,
        error=job.error,
    )


# Gate pipelines integrated directly
ARCHIVE_GATE_PIPELINES = {"archive-gate-a", "archive-gate-b", "archive-gate-c"}
MANAGED_PHOTOGRAPHY_PIPELINES = frozenset({"lux-depth", "lux-depth-v5", "lux-depth-v6"})
ALLOWED_PIPELINES = {"lux-depth-v3", *MANAGED_PHOTOGRAPHY_PIPELINES, *ARCHIVE_GATE_PIPELINES}
ARCHIVE_GATE_DEFAULT_COMMANDS = {
    "archive-gate-a": "fixity-scan",
    "archive-gate-b": "bag-build",
    "archive-gate-c": "mets-export",
}
ARCHIVE_BAG_DIR_DEFAULT = "bag"
ARCHIVE_BAG_REPORT_DEFAULT = "bag_build_report.json"
ARCHIVE_BAG_CONTENT_ROOTS = frozenset({"data", "bagit.txt", "bag-info.txt", "fetch.txt"})
ARCHIVE_GATE_ALLOWED_COMMANDS = {
    "archive-gate-a": {
        "fixity-scan",
        "fixity-verify",
        "manifest-build",
        "rights-apply",
    },
    "archive-gate-b": {"bag-build", "bag-validate", "dedup-plan"},
    "archive-gate-c": {"mets-export", "prov-export", "stac-export"},
}
ARCHIVE_INDEX_REQUIRED_COLUMNS = _portal_archive_index_preflight.ARCHIVE_INDEX_REQUIRED_COLUMNS
ARCHIVE_INDEX_PREFLIGHT_EXAMPLE_LIMIT = _portal_archive_index_preflight.ARCHIVE_INDEX_PREFLIGHT_EXAMPLE_LIMIT
ARCHIVE_INDEX_PREFLIGHT_PREVIEW_ROW_LIMIT = _portal_archive_index_preflight.ARCHIVE_INDEX_PREFLIGHT_PREVIEW_ROW_LIMIT
ARCHIVE_INDEX_PREFLIGHT_CACHE_MAX = _portal_archive_index_preflight.ARCHIVE_INDEX_PREFLIGHT_CACHE_MAX
ARCHIVE_INDEX_PREFLIGHT_SCAN_MODES = _portal_archive_index_preflight.ARCHIVE_INDEX_PREFLIGHT_SCAN_MODES
_ARCHIVE_INDEX_PREFLIGHT_CACHE_LOCK = _portal_archive_index_preflight._ARCHIVE_INDEX_PREFLIGHT_CACHE_LOCK
_ARCHIVE_INDEX_PREFLIGHT_CACHE = _portal_archive_index_preflight._ARCHIVE_INDEX_PREFLIGHT_CACHE
ALLOWED_QUALITY = {"standard", "premium", "apex"}
ALLOWED_BACKENDS = {"da3", "depth_pro"}
ALLOWED_DEPTH_DEVICES = {"cpu", "cuda", "mps"}
ALLOWED_RUN_CARD_VERSIONS = {"v1", "v2"}
ALLOWED_SEGMENTATION_BACKENDS = {"stub", "efficientsam", "sam2"}
ALLOWED_SEGMENTATION_CACHE_POLICIES = {"off", "read_write"}
ALLOWED_SAM2_MODEL_SIZES = {"base", "large"}
ALLOWED_GROUPING_MODES = {"single", "parent_dir"}
ALLOWED_RECONSTRUCTION_TIERS = {
    "apex_research",
    "apex_research_ultra",
    "experimental",
}
ALLOWED_RAW_INGEST_MODES = {"auto", "force_rawpy", "force_preview"}
ALLOWED_RAW_WB_MODES = {"camera"}
# Demosaic name validation: orchestrator-side syntactic gate only. The
# subprocess RAW worker holds the authoritative semantic gate
# (resolve_demosaic_algorithm), which reflects the installed LibRaw build's
# actual rawpy.DemosaicAlgorithm members and fails closed on unknown names.
# Curating a hard-coded allowlist here would artificially block valid members
# in newer/older LibRaw builds (e.g. AFD, VCD, VCD_MODIFIED_AHD).
try:
    from transformation_portal.core.raw_runtime import is_valid_demosaic_name as _is_valid_demosaic_name
except ImportError:  # pragma: no cover - defensive fallback if core import fails
    import re as _re

    _DEMOSAIC_NAME_RE = _re.compile(r"^[A-Z][A-Z0-9_]{0,31}$")

    def _is_valid_demosaic_name(name: object) -> bool:
        return isinstance(name, str) and bool(_DEMOSAIC_NAME_RE.fullmatch(name.strip().upper()))


ALLOWED_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}
ALLOWED_VLM_CAPTIONING_BACKENDS = {"fastvlm"}
FASTVLM_RUN_STATUS_VALUES = _execution_summary.FASTVLM_RUN_STATUS_VALUES
FASTVLM_RUNTIME_STATUS_ALIASES = _execution_summary.FASTVLM_RUNTIME_STATUS_ALIASES
ALLOWED_VLM_CAPTIONING_PROXY_FORMATS = {"png", "jpeg"}
ALLOWED_VLM_CAPTIONING_MODEL_ROLES = frozenset(FASTVLM_CHECKPOINT_DIRS.keys())
PORTAL_DEFAULT_DA3_MODEL_KEY = "da3-metric"
PORTAL_DA3_MODEL_KEY_BY_REGISTRY_KEY = {
    "da3_metric": "da3-metric",
    "da3_research": "da3-research",
}
DEPTH_BACKEND_ALIASES = {
    "depth_anything_v3": "da3",
    "depth-anything-v3": "da3",
}
VALIDATION_REASON_CODES = {
    "Unsupported pipeline": "unsupported_pipeline",
    "input_dir and output_dir are required": "missing_required_paths",
    "Invalid path value": "invalid_path_value",
    "Path shorthand traversal disallowed": "path_shorthand_traversal_disallowed",
    "Path outside allowed roots": "path_outside_allowed_roots",
    "SAM2 checkpoint path is not trusted": "untrusted_checkpoint_path",
    "SAM2 checkpoint path exceeds checksum verification size limit": "checkpoint_file_too_large",
    "Invalid quality_tier": "invalid_quality_tier",
    "Invalid depth_backend": "invalid_depth_backend",
    "Invalid model_key": "invalid_model_key",
    "Invalid segmentation_backend": "invalid_segmentation_backend",
    "Invalid sam2_model_size": "invalid_sam2_model_size",
    "Invalid reconstruction_tier": "invalid_reconstruction_tier",
    "Invalid raw_ingest_mode": "invalid_raw_ingest_mode",
    "Invalid raw_wb_mode": "invalid_raw_wb_mode",
    "Invalid raw_demosaic": "invalid_raw_demosaic",
    "Invalid log_level": "invalid_log_level",
    "Invalid vlm_captioning_backend": "invalid_vlm_captioning_backend",
    "Invalid vlm_captioning_model": "invalid_vlm_captioning_model",
    "Invalid vlm_captioning_proxy_format": "invalid_vlm_captioning_proxy_format",
    "Invalid vlm_captioning_max_side_px": "invalid_vlm_captioning_max_side_px",
    "Invalid fastvlm_timeout_seconds": "invalid_fastvlm_timeout_seconds",
    "verbose and quiet are mutually exclusive": "conflicting_log_verbosity_flags",
    "Archive governance runner unavailable": "archive_runner_unavailable",
    "Invalid archive_command": "invalid_archive_command",
    "Invalid archive integer option": "invalid_archive_integer_option",
}
PORTAL_SAFE_ERROR_MESSAGES = {
    "archive_index_root_mismatch": "Archive index rows must resolve under the selected archive root.",
    "archive_index_required": "An archive index artifact is required before dispatch.",
    "archive_runner_unavailable": "The selected archive command is unavailable in this environment.",
    "bag_dir_required": "A bag directory is required before dispatch.",
    "input_dir_required": "An existing input directory is required before dispatch.",
    "output_dir_unwritable": "The output directory or its parent is not writable.",
    "tenant_path_outside_workspace": "Tenant dispatch paths must stay within the tenant workspace or CAS root.",
    "invalid_depth_device": "The selected compute device is not supported.",
    "invalid_preset": "The selected preset is not supported.",
    "invalid_run_card_version": "The selected run card version is not supported.",
    "checkpoint_file_too_large": "Managed SAM2 checkpoint overrides exceed the checksum verification size limit.",
    "conflicting_log_verbosity_flags": "Verbose and quiet mode cannot both be enabled.",
    "hash_manifest_required": "A hash manifest artifact is required before dispatch.",
    "invalid_archive_command": "The selected archive command is not supported.",
    "invalid_archive_integer_option": "One or more archive numeric options are invalid.",
    "invalid_depth_backend": "The selected depth backend is not supported.",
    "invalid_event_type": "The telemetry event type is not supported.",
    "invalid_field": "The telemetry field is not supported.",
    "invalid_log_level": "The selected log level is not supported.",
    "invalid_model_key": "The selected DA3 model is not supported.",
    "invalid_path_value": "One or more configured paths are invalid.",
    "invalid_pipeline": "The selected pipeline is not supported.",
    "invalid_quality_tier": "The selected quality tier is not supported.",
    "invalid_raw_demosaic": "The selected RAW demosaic mode is not supported.",
    "invalid_raw_ingest_mode": "The selected RAW ingest mode is not supported.",
    "invalid_raw_wb_mode": "The selected RAW white-balance mode is not supported.",
    "invalid_reconstruction_tier": "The selected reconstruction tier is not supported.",
    "invalid_request": "The request contains invalid values.",
    "invalid_unicode_string": "The request contains a string that is not valid Unicode.",
    "invalid_sam2_model_size": "The selected SAM2 model size is not supported.",
    "invalid_segmentation_backend": "The selected segmentation backend is not supported.",
    "invalid_surface": "The telemetry surface is not supported.",
    "invalid_vlm_captioning_backend": "The selected captioning backend is not supported.",
    "invalid_vlm_captioning_model": "The selected captioning model is not supported.",
    "invalid_vlm_captioning_proxy_format": "The selected captioning proxy format is not supported.",
    "invalid_vlm_captioning_max_side_px": "The selected captioning proxy size is invalid.",
    "invalid_fastvlm_timeout_seconds": "The selected FastVLM timeout is invalid.",
    "captioning_feature_disabled": "FastVLM captioning is not enabled for this portal cohort.",
    "manifest_jsonl_required": "A manifest JSONL artifact is required before dispatch.",
    "missing_required_paths": "Input and output paths are required.",
    "non_finite_number": "The request contains a number that is not finite (NaN, Infinity or out of range).",
    "path_outside_allowed_roots": "Configured paths must stay within the allowed workspace roots.",
    "path_shorthand_traversal_disallowed": "Repo-local shorthand paths cannot include traversal segments.",
    "policy_yaml_required": "A rights policy YAML file is required before dispatch.",
    "rights_manifest_required": "A rights-manifest JSONL artifact is required before dispatch.",
    "runner_unavailable": "The selected pipeline runner is unavailable in this environment.",
    "da3_runtime_unavailable": "The selected DA3 runtime is unavailable.",
    "da3_model_non_commercial_required": "The selected DA3 model requires non-commercial acknowledgment.",
    "untrusted_checkpoint_path": "Managed SAM2 checkpoint overrides must use a repo-controlled or checksum-verified file.",
    "unsafe_path": "Configured paths must stay within the allowed workspace roots.",
    "unsupported_pipeline": "The selected pipeline is not supported.",
}
PORTAL_EVENT_TOKEN_RE = re.compile(r"^[a-z0-9][a-z0-9_.:-]{0,63}$")
PORTAL_ALLOWED_EVENT_TYPES = {
    "field_commit",
    "toggle_change",
    "preview_error_seen",
    "effective_config_opened",
    "config_exported",
    "step_completed",
    "job_submitted",
    "job_selected",
    "artifact_opened",
    "artifact_viewer_opened",
    "artifact_viewer_fallback",
    "artifact_compared",
    "run_details_opened",
    "cancel_requested",
    "stream_reconnected",
    "dispatch_blocked",
    "debug_bundle_guardrail_seen",
}
PORTAL_ALLOWED_EVENT_SURFACES = {
    "mission_control",
    "reconstruction_runtime",
    "effective_config",
    "dispatch",
    "build_stepper",
    "job_queue",
    "job_inspector",
    "artifact_review",
    "stream_transport",
}
PORTAL_ALLOWED_EVENT_FIELDS = {
    "accept_apple_depth_pro_research_license",
    "accept_research_tools_license",
    "debug_bundle_acknowledged",
    "depth_backend",
    "enable_reconstruction",
    "emit_scene_debug_bundle",
    "grouping_mode",
    "log_level",
    "max_gpu_workers",
    "max_workers",
    "max_gpu_workers_mode",
    "max_workers_mode",
    "model_key",
    "non_commercial_ok",
    "quality_tier",
    "raw_ingest_mode",
    "reconstruction_iterations",
    "reconstruction_tier",
    "sam2_crop_n_layers",
    "sam2_global_pass_longest_side",
    "sam2_max_concurrency",
    "sam2_model_size",
    "sam2_overlap_px",
    "sam2_points_per_batch",
    "sam2_points_per_side",
    "sam2_pred_iou_thresh",
    "sam2_stability_score_thresh",
    "sam2_tile_size_px",
    "sam2_tiling_enabled",
    "run_card_include_proofs",
    "run_card_version",
    "segmentation_backend",
    "segmentation_cache",
    "strict_segmentation",
    "vlm_captioning_enabled",
    "vlm_captioning_backend",
    "vlm_captioning_model",
    "vlm_captioning_proxy_format",
    "vlm_captioning_max_side_px",
    "fastvlm_python_executable",
    "fastvlm_mlx_vlm_dir",
    "fastvlm_timeout_seconds",
}
PORTAL_ALLOWED_RUM_EVENT_TYPES = {
    "portal_shell_rendered",
    "bootstrap_ready",
    "first_view_interactive",
    "core_web_vital",
    "queue_request",
    "sse_reconnect",
    "landing_rendered",
    "login_rendered",
    "login_submit_attempt",
    "login_submit_success",
    "login_submit_failure",
    "logout_submit_attempt",
    "logout_submit_success",
    "logout_submit_failure",
}
PORTAL_ALLOWED_RUM_ROUTES = {"/portal", "/", "/login", "/logout"}
PORTAL_ALLOWED_RUM_VIEWS = {
    "overview",
    "build",
    "operate",
    "review",
    "landing",
    "login",
}
PORTAL_ALLOWED_RUM_UNITS = {"ms", "score", "count"}
PORTAL_ALLOWED_RUM_METRICS = {
    "bootstrap_ready": {"duration"},
    "core_web_vital": {"cls", "inp", "lcp"},
    "first_view_interactive": {"duration"},
    "portal_shell_rendered": {"duration"},
    "queue_request": {"cancel", "submit"},
    "sse_reconnect": set(),
    "landing_rendered": {"duration"},
    "login_rendered": {"duration"},
    "login_submit_attempt": {"count"},
    "login_submit_success": {"duration"},
    "login_submit_failure": {"duration"},
    "logout_submit_attempt": {"count"},
    "logout_submit_success": {"duration"},
    "logout_submit_failure": {"duration"},
}
PATH_SCOPE_INPUT = "input"
PATH_SCOPE_OUTPUT = "output"
PATH_SCOPE_ANY = "path"
REPO_LOCAL_PATH_REPAIRED_CODE = "repo_local_path_repaired"
PATH_SHORTHAND_TRAVERSAL_DISALLOWED_CODE = "path_shorthand_traversal_disallowed"
PATH_FIELD_SPECS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("input_dir", ("input_dir", "inputDir"), PATH_SCOPE_INPUT),
    ("companions_manifest", ("companions_manifest",), PATH_SCOPE_INPUT),
    ("materials_manifest", ("materials_manifest",), PATH_SCOPE_INPUT),
    ("output_dir", ("output_dir", "outputDir"), PATH_SCOPE_OUTPUT),
    ("sam2_checkpoint_path", ("sam2_checkpoint_path", "sam2CheckpointPath"), PATH_SCOPE_INPUT),
    ("cameras_sidecar_path", ("cameras_sidecar_path", "camerasSidecarPath"), PATH_SCOPE_INPUT),
    ("fastvlm_python_executable", ("fastvlm_python_executable", "fastvlmPythonExecutable"), PATH_SCOPE_INPUT),
    ("fastvlm_mlx_vlm_dir", ("fastvlm_mlx_vlm_dir", "fastvlmMlxVlmDir"), PATH_SCOPE_INPUT),
    ("archive_index", ("archive_index", "archiveIndex"), PATH_SCOPE_ANY),
    ("manifest_jsonl", ("manifest_jsonl", "manifestJsonl"), PATH_SCOPE_OUTPUT),
    ("archive_root", ("archive_root", "archiveRoot"), PATH_SCOPE_INPUT),
    ("out_dir", ("out_dir", "outDir"), PATH_SCOPE_OUTPUT),
    ("hash_manifest", ("hash_manifest", "hashManifest"), PATH_SCOPE_OUTPUT),
    ("report_path", ("report_path", "reportPath"), PATH_SCOPE_OUTPUT),
    ("out_jsonl", ("out_jsonl", "outJsonl"), PATH_SCOPE_OUTPUT),
    ("out_summary", ("out_summary", "outSummary"), PATH_SCOPE_OUTPUT),
    ("policy_yaml", ("policy_yaml", "policyYaml"), PATH_SCOPE_INPUT),
    ("bag_dir", ("bag_dir", "bagDir"), PATH_SCOPE_OUTPUT),
    ("report_json", ("report_json", "reportJson"), PATH_SCOPE_OUTPUT),
    ("out_ledger", ("out_ledger", "outLedger"), PATH_SCOPE_OUTPUT),
    ("out_xml", ("out_xml", "outXml"), PATH_SCOPE_OUTPUT),
    ("out_prov_jsonld", ("out_prov_jsonld", "outProvJsonld"), PATH_SCOPE_OUTPUT),
    ("out_stac_catalog", ("out_stac_catalog", "outStacCatalog"), PATH_SCOPE_OUTPUT),
    ("out_stac_items_dir", ("out_stac_items_dir", "outStacItemsDir"), PATH_SCOPE_OUTPUT),
    ("rights_jsonl", ("rights_jsonl", "rightsJsonl"), PATH_SCOPE_INPUT),
)
LUX_PORTAL_DEFAULT_ARGS: Dict[str, Any] = {
    "preset": "premium",
    "quality_tier": "apex",
    "depth_backend": "da3",
    "model_key": "da3-metric",
    "depth_device": "cpu",
    "enable_segmentation": False,
    "segmentation_backend": "stub",
    "segmentation_cache": "read_write",
    "sam2_model_size": "base",
    "sam2_tiling_enabled": False,
    "sam2_tile_size_px": 1536,
    "sam2_overlap_px": 256,
    "sam2_global_pass_longest_side": 1280,
    "sam2_max_concurrency": 1,
    "sam2_points_per_side": 32,
    "sam2_points_per_batch": 64,
    "sam2_pred_iou_thresh": 0.88,
    "sam2_stability_score_thresh": 0.85,
    "sam2_crop_n_layers": 1,
    "strict_segmentation": False,
    "materials_v3": True,
    "pbr": True,
    "save_float_depth": False,
    "cache_depth": True,
    "enable_v2": False,
    "v2_preset": "default",
    "v2_input_color": "auto",
    "output_bit_depth": 16,
    "emit_run_card": True,
    "run_card_version": "v1",
    "run_card_include_proofs": False,
    "non_commercial_ok": False,
    "accept_apple_depth_pro_research_license": False,
    "accept_research_tools_license": False,
    "enable_reconstruction": False,
    "grouping_mode": "single",
    "reconstruction_iterations": 1000,
    "reconstruction_tier": "apex_research",
    "emit_scene_debug_bundle": False,
    "force_depth": False,
    "strict_inputs": False,
    "verify_images": False,
    "allow_semantic_fallback": False,
    "raw_ingest_mode": "auto",
    "raw_wb_mode": "camera",
    "raw_demosaic": "AHD",
    "vlm_captioning_enabled": False,
    "vlm_captioning_backend": "fastvlm",
    "vlm_captioning_model": "default",
    "vlm_captioning_proxy_format": "png",
    "vlm_captioning_max_side_px": 1600,
    "fastvlm_python_executable": "",
    "fastvlm_mlx_vlm_dir": "",
    "fastvlm_timeout_seconds": 180,
    "verbose": False,
    "quiet": False,
    "overwrite": False,
}
LUX_RECONSTRUCTION_INACTIVE_FIELDS = (
    "grouping_mode",
    "cameras_sidecar_path",
    "reconstruction_iterations",
    "reconstruction_tier",
    "emit_scene_debug_bundle",
)
LUX_RECONSTRUCTION_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "grouping_mode": ("grouping_mode", "groupingMode"),
    "cameras_sidecar_path": ("cameras_sidecar_path", "camerasSidecarPath"),
    "reconstruction_iterations": ("reconstruction_iterations", "reconstructionIterations"),
    "reconstruction_tier": ("reconstruction_tier", "reconstructionTier"),
    "emit_scene_debug_bundle": ("emit_scene_debug_bundle", "emitSceneDebugBundle"),
}
LUX_DEPRECATED_OUTPUT_FIELD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "emit_marketing": ("emit_marketing", "emitMarketing"),
    "emit_report": ("emit_report", "emitReport"),
}
LUX_DEPRECATED_BIT_DEPTH_ALIASES: Dict[str, Tuple[str, ...]] = {
    "emit_master16": ("emit_master16", "emitMaster16"),
    "emit_upscaled16": ("emit_upscaled16", "emitUpscaled16"),
}
LUX_DEBUG_BUNDLE_DESTINATION_TEMPLATE = "reconstruction/<scene-fingerprint>/debug"

PORTAL_EVENT_LOG_PATH = _portal_telemetry_sink_path_from_env("TP_PORTAL_EVENT_LOG_PATH")
PORTAL_RUM_LOG_PATH = _portal_telemetry_sink_path_from_env("TP_PORTAL_RUM_LOG_PATH")


class JobPreflightError(RuntimeError):
    """Raised when a job fails readiness preflight before argv construction."""

    def __init__(
        self,
        reason: str,
        *,
        field: Optional[str] = None,
        message: str = "job blocked by readiness preflight",
        status_code: int = 400,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.field = field
        self.message = message
        self.status_code = status_code
        self.extra = extra or {}

    @property
    def details(self) -> Dict[str, Any]:
        details: Dict[str, Any] = {"reason": self.reason}
        if self.field:
            details["field"] = self.field
        details.update(self.extra)
        return details


@dataclass(frozen=True)
class DispatchFilesystemPreflight:
    input_dir: Optional[Path] = None
    output_dir: Optional[Path] = None


def _now() -> float:
    return time.time()


def _sse(event: str, data: Dict[str, Any], *, event_id: Optional[int | str] = None) -> str:
    # SSE payload: event type + JSON data, double newline.
    payload = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    event_id_line = "" if event_id is None else f"id: {event_id}\n"
    return f"{event_id_line}event: {event}\ndata: {payload}\n\n"


def _sse_heartbeat() -> str:
    # Native EventSource hides comments; the unpersisted event makes transport
    # liveness observable without allocating or advancing a replay cursor.
    return ": heartbeat\n\n" + _sse("heartbeat", {})


def _error_obj(
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    retriable: Optional[bool] = None,
) -> Dict[str, Any]:
    """Construct a wire-shape error dict for ``ApiEnvelope.error`` / ``Job.error``.

    Phase 2.D adds the optional ``retriable`` field so callers can
    distinguish executor-level failures (``retriable=False`` —
    re-running the same job will fail the same way) from broker-level
    failures (``retriable=True`` — ``worker_lost`` etc., the job
    payload is intact and a retry can succeed).

    Emission rules:

    - Callers that pass ``retriable=False`` / ``retriable=True``
      embed the field on the wire. Phase 2.D opts the executor
      failure paths (``RUNNER_EXIT_NONZERO`` / ``RUNNER_NOT_FOUND``
      / ``RUNNER_ERROR``) into ``retriable=False``, so those
      payloads now grow a ``retriable`` key — clients that did not
      previously see the field will start seeing it. The change is
      additive (no existing key changes type or value), so JSON
      consumers that ignore unknown fields are unaffected.
    - Callers that omit the argument (``retriable=None``) get the
      pre-Phase-2.D shape with no ``retriable`` key. The
      orchestrator's many non-executor errors (HTTP-level
      validation, request-parse failures, etc.) still use this
      path, so a typical 4xx envelope on the wire is byte-identical
      to its pre-2.D form.
    """
    payload: Dict[str, Any] = {"code": code, "message": message, "details": details or {}}
    if retriable is not None:
        payload["retriable"] = retriable
    return payload


def _api_envelope(
    schema: str,
    *,
    success: bool,
    data: Optional[Dict[str, Any]] = None,
    error: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {"schema": schema, "success": success, "data": data, "error": error}


def _error_response(
    status_code: int,
    *,
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
    schema: str = "tp.orchestrator.error.v1",
    headers: Optional[Mapping[str, str]] = None,
    retriable: Optional[bool] = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_api_envelope(
            schema,
            success=False,
            data=None,
            error=_error_obj(code, message, details, retriable=retriable),
        ),
        headers=headers,
    )


def _auth_mode() -> str:
    return "direct_debug"


def _readiness_issue(
    reason: str,
    *,
    severity: str,
    message: str,
    field: Optional[str] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    issue: Dict[str, Any] = {
        "reason": reason,
        "severity": severity,
        "message": message,
    }
    if field:
        issue["field"] = field
    if path:
        issue["path"] = path
    return issue


def _execution_storage_readiness_issue() -> Optional[Dict[str, Any]]:
    from transformation_portal.orchestrator.execution_workspace import execution_workspace_base

    try:
        execution_workspace_base(require_configured=True)
    except (OSError, ArtifactStoreError):
        return _readiness_issue(
            "execution_storage_unavailable",
            severity="blocked",
            message="The server's protected execution storage is unavailable. Contact your portal operator.",
        )
    return None


def _with_readiness_blocker(readiness_payload: Dict[str, Any], issue: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **readiness_payload,
        "status": "blocked",
        "missing_prerequisites": [*(readiness_payload.get("missing_prerequisites") or []), issue],
    }


def _module_available(module_name: str) -> bool:
    try:
        return find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _resolve_lux_depth_canary_runtime() -> Optional[Path]:
    configured = os.getenv("TRANSFORMATION_PORTAL_DA3_PYTHON", "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.exists():
            return candidate.resolve()

    repo_local = REPO_ROOT / ".runtime" / "Depth-Anything-3" / ".venv-da3" / "bin" / "python"
    if repo_local.exists():
        return repo_local.resolve()
    return None


def _validate_existing_path(
    raw_value: Any,
    *,
    field: str,
    allowed_roots: List[Path],
    missing_reason: str,
    missing_message: str,
    expected_type: str,
    required: bool,
) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    text = str(raw_value or "").strip()
    if not text:
        if required:
            return None, _readiness_issue(
                missing_reason,
                severity="blocked",
                message=missing_message,
                field=field,
            )
        return None, None

    try:
        candidate_real = _resolve_allowed_request_path(text, allowed_roots)
    except _PortalValidationReasonError:
        return None, _readiness_issue(
            "unsafe_path",
            severity="blocked",
            message=f"{field} must stay within allowed roots.",
            field=field,
            path=text,
        )
    except (OSError, RuntimeError, ValueError):
        return None, _readiness_issue(
            "unsafe_path",
            severity="blocked",
            message=f"{field} must stay within allowed roots.",
            field=field,
            path=text,
        )

    resolved = str(candidate_real)
    trusted_entry = _trusted_allowed_entry(candidate_real, allowed_roots)
    if trusted_entry is None:
        return resolved, _readiness_issue(
            missing_reason,
            severity="blocked",
            message=missing_message,
            field=field,
            path=resolved,
        )

    try:
        if expected_type == "file" and not trusted_entry.is_file():
            return resolved, _readiness_issue(
                missing_reason,
                severity="blocked",
                message=missing_message,
                field=field,
                path=resolved,
            )
        if expected_type == "dir" and not trusted_entry.is_dir():
            return resolved, _readiness_issue(
                missing_reason,
                severity="blocked",
                message=missing_message,
                field=field,
                path=resolved,
            )
    except OSError:
        return resolved, _readiness_issue(
            missing_reason,
            severity="blocked",
            message=missing_message,
            field=field,
            path=resolved,
        )
    return resolved, None


_archive_index_preflight_example = _portal_archive_index_preflight._archive_index_preflight_example
_archive_index_preflight_result = _portal_archive_index_preflight._archive_index_preflight_result
_archive_index_preflight_message = _portal_archive_index_preflight._archive_index_preflight_message
_archive_index_preflight_primary_reason = _portal_archive_index_preflight._archive_index_preflight_primary_reason
_archive_index_preflight_root_reason = _portal_archive_index_preflight._archive_index_preflight_root_reason
_is_drive_prefixed_relpath = _portal_archive_index_preflight._is_drive_prefixed_relpath
_archive_index_preflight_scan_mode = _portal_archive_index_preflight._archive_index_preflight_scan_mode
_archive_index_preflight_row_limit = _portal_archive_index_preflight._archive_index_preflight_row_limit
_copy_archive_index_preflight_result = _portal_archive_index_preflight._copy_archive_index_preflight_result
_archive_index_preflight_cache_key = _portal_archive_index_preflight._archive_index_preflight_cache_key


def _trusted_existing_entry_without_realpath(
    path_value: Any,
    allowed_roots: List[Path],
) -> Optional[Path]:
    return _portal_archive_index_preflight._trusted_existing_entry_without_realpath(
        path_value,
        allowed_roots,
        repo_root=REPO_ROOT,
    )


_validate_archive_index_relpath = _portal_archive_index_preflight._validate_archive_index_relpath


def _validate_archive_index_against_root(
    archive_index: Path,
    archive_root: Path,
    *,
    scan_mode: str = "full",
) -> Dict[str, Any]:
    return _portal_archive_index_preflight._validate_archive_index_against_root(
        archive_index,
        archive_root,
        scan_mode=scan_mode,
        allowed_path_roots=ALLOWED_PATH_ROOTS,
        allowed_input_roots=ALLOWED_INPUT_ROOTS,
        repo_root=REPO_ROOT,
        cache=_ARCHIVE_INDEX_PREFLIGHT_CACHE,
        cache_lock=_ARCHIVE_INDEX_PREFLIGHT_CACHE_LOCK,
        cache_max_entries=ARCHIVE_INDEX_PREFLIGHT_CACHE_MAX,
        relpath_validator=_validate_archive_index_relpath,
    )


def _lux_depth_readiness(args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    runner_available = _lux_depth_runner_available()
    canary_runtime = _resolve_lux_depth_canary_runtime()
    canary_status = (
        "ready"
        if canary_runtime is not None
        else "degraded" if (_module_available("torch") and _module_available("transformers")) else "unavailable"
    )

    issues: List[Dict[str, Any]] = []
    notes = [
        "Base readiness covers runner invocation, path safety, and orchestrator preflight.",
        "Canary readiness is reported separately; selected DA3 dispatch requires a runnable DA3 runtime.",
    ]
    selected_model: Dict[str, Any] = {
        "backend": "",
        "model_key": "",
        "canonical_model_key": "",
        "repo_id": "",
        "license_id": "",
        "requires_non_commercial_ok": False,
        "runtime_available": None,
        "status": "not_selected",
    }
    if not runner_available:
        issues.append(
            _readiness_issue(
                "runner_unavailable",
                severity="blocked",
                message="Lux Depth runner module is not importable in the active environment.",
            )
        )
    if canary_status == "ready":
        notes.append(f"{DA3_CANARY_RUNTIME_NOTE_PREFIX}{canary_runtime}.")
    elif canary_status == "degraded":
        notes.append("ML libraries are present in the active environment, but no isolated DA3 runtime contract was found.")
    else:
        notes.append("No DA3 canary runtime contract was found; model execution remains optional and unverified.")

    if args is not None:
        selected_backend = _canonical_depth_backend(_pick(args, "depth_backend", "depthBackend", default="da3")) or "da3"
        if selected_backend == "da3":
            selected_model_key = _canonical_da3_model_key(
                _pick(args, "model_key", "modelKey", default=PORTAL_DEFAULT_DA3_MODEL_KEY)
            )
            selected_spec = _da3_model_spec_for_portal_key(selected_model_key)
            selected_model.update(
                {
                    "backend": "da3",
                    "model_key": selected_model_key,
                    "canonical_model_key": getattr(selected_spec, "key", "") if selected_spec is not None else "",
                    "repo_id": getattr(selected_spec, "repo_id", "") if selected_spec is not None else "",
                    "license_id": getattr(selected_spec, "license_id", "") if selected_spec is not None else "",
                    "requires_non_commercial_ok": (
                        bool(getattr(selected_spec, "requires_non_commercial_ok", False))
                        if selected_spec is not None
                        else False
                    ),
                    "runtime_available": canary_runtime is not None,
                    "status": "ready" if canary_runtime is not None and selected_spec is not None else "blocked",
                }
            )
            if selected_spec is None:
                issues.append(
                    _readiness_issue(
                        "invalid_model_key",
                        severity="blocked",
                        message="The selected DA3 model is not supported.",
                        field="model_key",
                    )
                )
            if (
                selected_spec is not None
                and bool(getattr(selected_spec, "requires_non_commercial_ok", False))
                and not _as_bool(
                    _pick(args, "non_commercial_ok", "nonCommercialOk", default=False),
                    default=False,
                )
            ):
                issues.append(
                    _readiness_issue(
                        "da3_model_non_commercial_required",
                        severity="blocked",
                        message="The selected DA3 research model requires a non-commercial acknowledgment.",
                        field="non_commercial_ok",
                    )
                )
            if canary_runtime is None:
                issues.append(
                    _readiness_issue(
                        "da3_runtime_unavailable",
                        severity="blocked",
                        message=(
                            "The selected DA3 backend requires the repo-local DA3 runtime before dispatch. "
                            "Run ./scripts/setup/install_da3_runtime.sh or set TRANSFORMATION_PORTAL_DA3_PYTHON."
                        ),
                        field="depth_backend",
                    )
                )
        elif selected_backend == "depth_pro":
            selected_model.update(
                {
                    "backend": "depth_pro",
                    "model_key": "apple/ml-depth-pro",
                    "canonical_model_key": "depth_pro",
                    "repo_id": "apple/ml-depth-pro",
                    "license_id": "apple-depth-pro-research",
                    "requires_non_commercial_ok": True,
                    "runtime_available": None,
                    "status": "research_ack_required",
                }
            )
        for field, keys, roots in (
            ("input_dir", ("input_dir", "inputDir"), ALLOWED_INPUT_ROOTS),
            ("output_dir", ("output_dir", "outputDir"), ALLOWED_OUTPUT_ROOTS),
        ):
            raw_value = _pick(args, *keys, default="")
            text = str(raw_value or "").strip()
            if not text:
                continue
            try:
                _validate_path_against_roots(text, roots)
            except ValueError:
                issues.append(
                    _readiness_issue(
                        "unsafe_path",
                        severity="blocked",
                        message=f"{field} must stay within allowed roots.",
                        field=field,
                        path=text,
                    )
                )

    status = "blocked" if any(item["severity"] == "blocked" for item in issues) else "ready"
    return {
        "status": status,
        "canonical_command": "lux-depth-v3",
        "missing_prerequisites": issues,
        "runner_details": {
            "type": "python_module",
            "available": runner_available,
            "module": LUX_DEPTH_MODULE,
            "command": _lux_depth_runner_command(),
            "python_executable": sys.executable,
        },
        "notes": notes,
        "canary_status": canary_status,
        "selected_model": selected_model,
    }


def _archive_gate_readiness(
    pipeline: str,
    args: Optional[Dict[str, Any]] = None,
    *,
    require_dispatch_inputs: bool,
    archive_index_scan_mode: str = "full",
) -> Dict[str, Any]:
    command = ARCHIVE_GATE_DEFAULT_COMMANDS[pipeline]
    if args:
        candidate = str(_pick(args, "archive_command", "archiveCommand", default=command) or "").strip()
        if candidate:
            command = candidate

    issues: List[Dict[str, Any]] = []
    notes: List[str] = []
    runner_available = ARCHIVE_GOVERNANCE_SCRIPT.is_file()
    if not runner_available:
        issues.append(
            _readiness_issue(
                "runner_unavailable",
                severity="blocked",
                message="Archive governance runner script is missing.",
            )
        )

    if command not in ARCHIVE_GATE_ALLOWED_COMMANDS[pipeline]:
        issues.append(
            _readiness_issue(
                "invalid_archive_command",
                severity="blocked",
                message=f"{command!r} is not allowed for {pipeline}.",
                field="archive_command",
            )
        )

    def _append_issue(issue: Optional[Dict[str, Any]]) -> None:
        if issue is not None:
            issues.append(issue)

    if args is not None:
        for field, keys, roots in (
            ("input_dir", ("input_dir", "inputDir"), ALLOWED_INPUT_ROOTS),
            ("output_dir", ("output_dir", "outputDir"), ALLOWED_OUTPUT_ROOTS),
        ):
            raw_value = _pick(args, *keys, default="")
            text = str(raw_value or "").strip()
            if not text:
                continue
            try:
                _validate_path_against_roots(text, roots)
            except ValueError:
                issues.append(
                    _readiness_issue(
                        "unsafe_path",
                        severity="blocked",
                        message=f"{field} must stay within allowed roots.",
                        field=field,
                        path=text,
                    )
                )

    if pipeline == "archive-gate-a":
        notes.append("Canonical archive-gate-a dispatch expects fixity-scan with an existing archive index.")
        if command == "fixity-scan":
            archive_index_value = _pick(args or {}, "archive_index", "archiveIndex", default="")
            if require_dispatch_inputs:
                archive_index_path, issue = _validate_existing_path(
                    archive_index_value,
                    field="archive_index",
                    allowed_roots=ALLOWED_PATH_ROOTS,
                    missing_reason="archive_index_required",
                    missing_message="Provide an existing archive index before dispatch.",
                    expected_type="file",
                    required=True,
                )
                _append_issue(issue)
                archive_root_value = _pick(
                    args or {},
                    "archive_root",
                    "archiveRoot",
                    default=_pick(args or {}, "input_dir", "inputDir", default=""),
                )
                archive_root_field = (
                    "archive_root"
                    if _pick(args or {}, "archive_root", "archiveRoot", default=None) is not None
                    else "input_dir"
                )
                archive_root_path, archive_root_issue = _validate_existing_path(
                    archive_root_value,
                    field=archive_root_field,
                    allowed_roots=ALLOWED_INPUT_ROOTS,
                    missing_reason="input_dir_required",
                    missing_message="Provide an existing archive root before dispatch.",
                    expected_type="dir",
                    required=True,
                )
                _append_issue(archive_root_issue)
                if archive_index_path and archive_root_path and issue is None and archive_root_issue is None:
                    index_preflight = _validate_archive_index_against_root(
                        Path(str(archive_index_value)),
                        Path(str(archive_root_value)),
                        scan_mode=archive_index_scan_mode,
                    )
                    root_reason = _archive_index_preflight_root_reason(index_preflight)
                    if root_reason is not None:
                        issues.append(
                            _readiness_issue(
                                "input_dir_required" if root_reason != "archive_root_symlink" else "unsafe_path",
                                severity="blocked",
                                message=(
                                    "Archive root must be an existing directory before dispatch."
                                    if root_reason != "archive_root_symlink"
                                    else "Archive root must be a real directory, not a symlink."
                                ),
                                field=archive_root_field,
                                path=archive_root_path,
                            )
                        )
                    elif not index_preflight["ok"]:
                        issues.append(
                            _readiness_issue(
                                "archive_index_root_mismatch",
                                severity="blocked",
                                message=_archive_index_preflight_message(index_preflight),
                                field="archive_index",
                                path=archive_index_path,
                            )
                        )
            else:
                issues.append(
                    _readiness_issue(
                        "archive_index_required",
                        severity="degraded",
                        message="An existing archive index is required at dispatch time.",
                        field="archive_index",
                    )
                )
        elif require_dispatch_inputs and command == "fixity-verify":
            _, issue = _validate_existing_path(
                _pick(args or {}, "hash_manifest", "hashManifest", default=""),
                field="hash_manifest",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="hash_manifest_required",
                missing_message="Provide an existing hash manifest before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
        elif require_dispatch_inputs and command == "manifest-build":
            _, issue = _validate_existing_path(
                _pick(args or {}, "archive_index", "archiveIndex", default=""),
                field="archive_index",
                allowed_roots=ALLOWED_PATH_ROOTS,
                missing_reason="archive_index_required",
                missing_message="Provide an existing archive index before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
            _, issue = _validate_existing_path(
                _pick(args or {}, "hash_manifest", "hashManifest", default=""),
                field="hash_manifest",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="hash_manifest_required",
                missing_message="Provide an existing hash manifest before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
        elif require_dispatch_inputs and command == "rights-apply":
            _, issue = _validate_existing_path(
                _pick(args or {}, "manifest_jsonl", "manifestJsonl", default=""),
                field="manifest_jsonl",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="manifest_jsonl_required",
                missing_message="Provide an existing manifest JSONL before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
            _, issue = _validate_existing_path(
                _pick(args or {}, "policy_yaml", "policyYaml", default=""),
                field="policy_yaml",
                allowed_roots=ALLOWED_INPUT_ROOTS,
                missing_reason="policy_yaml_required",
                missing_message="Provide an existing rights policy YAML before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
    elif pipeline == "archive-gate-b":
        notes.append("Canonical dispatch for this archive stage requires a prior rights-manifest artifact.")
        if command == "bag-build":
            if require_dispatch_inputs:
                _, issue = _validate_existing_path(
                    _pick(args or {}, "manifest_jsonl", "manifestJsonl", default=""),
                    field="manifest_jsonl",
                    allowed_roots=ALLOWED_OUTPUT_ROOTS,
                    missing_reason="rights_manifest_required",
                    missing_message="Provide an existing rights-manifest JSONL artifact before dispatch.",
                    expected_type="file",
                    required=True,
                )
                _append_issue(issue)
            else:
                issues.append(
                    _readiness_issue(
                        "rights_manifest_required",
                        severity="blocked",
                        message="A rights-manifest JSONL artifact from a prior archive stage is required.",
                        field="manifest_jsonl",
                    )
                )
        elif require_dispatch_inputs and command == "bag-validate":
            _, issue = _validate_existing_path(
                _pick(args or {}, "bag_dir", "bagDir", default=""),
                field="bag_dir",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="bag_dir_required",
                missing_message="Provide an existing bag directory before dispatch.",
                expected_type="dir",
                required=True,
            )
            _append_issue(issue)
        elif require_dispatch_inputs and command == "dedup-plan":
            _, issue = _validate_existing_path(
                _pick(args or {}, "manifest_jsonl", "manifestJsonl", default=""),
                field="manifest_jsonl",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="rights_manifest_required",
                missing_message="Provide an existing rights-manifest JSONL artifact before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)
    else:
        notes.append("Canonical dispatch for this archive stage requires a prior rights-manifest artifact.")
        if command == "mets-export":
            if require_dispatch_inputs:
                _, issue = _validate_existing_path(
                    _pick(args or {}, "manifest_jsonl", "manifestJsonl", default=""),
                    field="manifest_jsonl",
                    allowed_roots=ALLOWED_OUTPUT_ROOTS,
                    missing_reason="rights_manifest_required",
                    missing_message="Provide an existing rights-manifest JSONL artifact before dispatch.",
                    expected_type="file",
                    required=True,
                )
                _append_issue(issue)
            else:
                issues.append(
                    _readiness_issue(
                        "rights_manifest_required",
                        severity="blocked",
                        message="A rights-manifest JSONL artifact from a prior archive stage is required.",
                        field="manifest_jsonl",
                    )
                )
        elif require_dispatch_inputs and command in {"prov-export", "stac-export"}:
            _, issue = _validate_existing_path(
                _pick(args or {}, "manifest_jsonl", "manifestJsonl", default=""),
                field="manifest_jsonl",
                allowed_roots=ALLOWED_OUTPUT_ROOTS,
                missing_reason="rights_manifest_required",
                missing_message="Provide an existing rights-manifest JSONL artifact before dispatch.",
                expected_type="file",
                required=True,
            )
            _append_issue(issue)

    blocked = any(item["severity"] == "blocked" for item in issues)
    degraded = any(item["severity"] == "degraded" for item in issues)
    status = "blocked" if blocked else "degraded" if degraded else "ready"
    return {
        "status": status,
        "canonical_command": ARCHIVE_GATE_DEFAULT_COMMANDS[pipeline],
        "missing_prerequisites": issues,
        "runner_details": {
            "type": "python_script",
            "available": runner_available,
            "script_path": str(ARCHIVE_GOVERNANCE_SCRIPT),
            "python_executable": sys.executable,
            "command": [sys.executable, str(ARCHIVE_GOVERNANCE_SCRIPT), "--json", command],
        },
        "notes": notes,
    }


def _evaluate_pipeline_readiness(
    pipeline: str,
    args: Optional[Dict[str, Any]] = None,
    *,
    require_dispatch_inputs: bool = False,
    archive_index_scan_mode: str = "full",
) -> Dict[str, Any]:
    if pipeline not in ALLOWED_PIPELINES:
        return {
            "status": "blocked",
            "canonical_command": "",
            "missing_prerequisites": [
                _readiness_issue(
                    "unsupported_pipeline",
                    severity="blocked",
                    message=f"Unsupported pipeline {pipeline!r}.",
                    field="pipeline",
                )
            ],
            "runner_details": {},
            "notes": [],
        }

    normalized_args = args
    normalization_errors: List[Dict[str, Any]] = []
    if isinstance(args, dict):
        normalized_args, _, normalization_errors = _normalize_operator_payload_paths(pipeline, args)

    if pipeline == "lux-depth":
        from transformation_portal.portal.lux_depth_jobs import managed_lux_depth_readiness

        readiness_payload = managed_lux_depth_readiness((normalized_args or {}).get("workflow", "process"))
    elif pipeline == "lux-depth-v6":
        from transformation_portal.portal.photography_v6_jobs import managed_v6_readiness

        readiness_payload = managed_v6_readiness()
    elif pipeline == "lux-depth-v5":
        from transformation_portal.portal.photography_jobs import managed_photography_readiness

        readiness_payload = managed_photography_readiness()
    elif pipeline == "lux-depth-v3":
        readiness_payload = _lux_depth_readiness(normalized_args)
    else:
        readiness_payload = _archive_gate_readiness(
            pipeline,
            normalized_args,
            require_dispatch_inputs=require_dispatch_inputs,
            archive_index_scan_mode=archive_index_scan_mode,
        )

    if normalization_errors:
        synthesized = [
            _readiness_issue(
                _portal_reason_code(issue.get("code")),
                severity="blocked",
                message=str(issue.get("message") or "Configured path shorthand is invalid."),
                field=str(issue.get("field") or "payload"),
            )
            for issue in normalization_errors
        ]
        readiness_payload["missing_prerequisites"] = synthesized + list(readiness_payload.get("missing_prerequisites") or [])
        readiness_payload["status"] = "blocked"
    return readiness_payload


def _enforce_job_readiness_preflight(
    pipeline: str,
    readiness_snapshot: Dict[str, Any],
) -> None:
    if readiness_snapshot.get("status") != "blocked":
        return

    issues = readiness_snapshot.get("missing_prerequisites") or []
    first_issue = issues[0] if issues else {}
    raise JobPreflightError(
        str(first_issue.get("reason") or "invalid_request"),
        field=str(first_issue.get("field") or "payload"),
        message=str(first_issue.get("message") or "job blocked by readiness preflight"),
        status_code=400,
        extra={"pipeline": pipeline},
    )


def _enforce_dispatch_value_preflight(
    pipeline: str,
    execution_args: Dict[str, Any],
) -> None:
    """Validate enum-style fields at dispatch to match preview validation.

    Preview already rejects invalid preset / depth_device / run_card_version,
    but dispatch historically trusted execution_args and happily forwarded
    arbitrary strings to the runner. This closes that gap so preview and
    dispatch reject the same inputs.
    """

    if pipeline == "lux-depth-v3":
        allowed_presets = _allowed_preset_names(pipeline)
        preset_value = str(_pick(execution_args, "preset", default="") or "").strip()
        if preset_value and allowed_presets and preset_value not in allowed_presets:
            raise JobPreflightError(
                "invalid_preset",
                field="preset",
                message="The selected preset is not supported.",
                status_code=400,
                extra={"pipeline": pipeline},
            )

        device_value = str(_pick(execution_args, "depth_device", "depthDevice", default="") or "").strip().lower()
        if device_value and device_value not in ALLOWED_DEPTH_DEVICES:
            raise JobPreflightError(
                "invalid_depth_device",
                field="depth_device",
                message="The selected compute device is not supported.",
                status_code=400,
                extra={"pipeline": pipeline},
            )

        run_card_value = str(_pick(execution_args, "run_card_version", "runCardVersion", default="") or "").strip().lower()
        if run_card_value and run_card_value not in ALLOWED_RUN_CARD_VERSIONS:
            raise JobPreflightError(
                "invalid_run_card_version",
                field="run_card_version",
                message="Run card version must be v1 or v2.",
                status_code=400,
                extra={"pipeline": pipeline},
            )


def _enforce_dispatch_filesystem_preflight(
    pipeline: str,
    execution_args: Dict[str, Any],
) -> DispatchFilesystemPreflight:
    """Read-only validation of dispatch filesystem inputs.

    Verifies that ``input_dir`` exists inside an allowed root, validates the
    requested ``output_dir`` root, and returns trusted paths. The caller should
    ``mkdir`` ``output_dir`` *after* the job admission gate succeeds (so a 429
    reject does not leave behind empty directories under load). Each path
    component is walked via
    :func:`_trusted_existing_dir` / :func:`_trusted_creatable_dir`, which
    iterate ``Path.iterdir()`` rather than passing user-controlled strings to
    filesystem APIs — this also satisfies the CodeQL ``py/path-injection``
    detector.

    Raises :class:`JobPreflightError` with a portal-safe reason on failure.
    """

    input_dir_trusted: Optional[Path] = None
    input_dir_raw = str(_pick(execution_args, "input_dir", "inputDir", default="")).strip()
    if input_dir_raw:
        input_dir_trusted = _trusted_existing_dir(input_dir_raw, ALLOWED_INPUT_ROOTS)
        if input_dir_trusted is None:
            raise JobPreflightError(
                "input_dir_required",
                field="input_dir",
                message="An existing input directory is required before dispatch.",
                status_code=400,
                extra={"pipeline": pipeline},
            )

    output_dir_raw = str(_pick(execution_args, "output_dir", "outputDir", default="")).strip()
    if not output_dir_raw:
        return DispatchFilesystemPreflight(input_dir=input_dir_trusted, output_dir=None)

    output_dir_trusted = _trusted_creatable_dir(output_dir_raw, ALLOWED_OUTPUT_ROOTS)
    if output_dir_trusted is None:
        raise JobPreflightError(
            "output_dir_unwritable",
            field="output_dir",
            message="The output directory or its parent is not writable.",
            status_code=400,
            extra={"pipeline": pipeline},
        )
    # Confirm the deepest existing ancestor is writable without creating
    # anything yet; the actual mkdir happens after admission succeeds.
    existing_ancestor = output_dir_trusted
    while not existing_ancestor.exists():
        parent = existing_ancestor.parent
        if parent == existing_ancestor:
            break
        existing_ancestor = parent
    if not os.access(str(existing_ancestor), os.W_OK):
        raise JobPreflightError(
            "output_dir_unwritable",
            field="output_dir",
            message="The output directory or its parent is not writable.",
            status_code=400,
            extra={"pipeline": pipeline},
        )
    return DispatchFilesystemPreflight(input_dir=input_dir_trusted, output_dir=output_dir_trusted)


def _materialize_dispatch_output_dir(
    pipeline: str,
    output_dir_trusted: Optional[Path],
) -> None:
    """Create the trusted output directory after job admission succeeds.

    Splitting mkdir from preflight prevents accumulation of empty directories
    when dispatch is rejected post-preflight (e.g. by the concurrency gate).
    The path here was validated component-by-component via iterdir(); only
    the final ``mkdir`` is necessary to materialise it.
    """

    if output_dir_trusted is None:
        return
    try:
        output_dir_trusted.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise JobPreflightError(
            "output_dir_unwritable",
            field="output_dir",
            message="The output directory or its parent is not writable.",
            status_code=400,
            extra={"pipeline": pipeline},
        ) from None


HTTP_STATUS_ERROR_CODES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "REQUEST_TOO_LARGE",
    429: "RATE_LIMITED",
    500: "INTERNAL_ERROR",
    503: "SERVICE_UNAVAILABLE",
}

PUBLIC_HTTP_ERROR_MESSAGES = {
    400: "invalid request",
    401: "unauthorized",
    403: "forbidden",
    404: "not found",
    405: "method not allowed",
    413: "request body too large",
    429: "rate limit exceeded",
    500: "internal server error",
    503: "service unavailable",
}


def _is_versioned_api_path(path: str) -> bool:
    return path.startswith(("/v1/", "/v2/"))


def _http_status_error_code(status_code: int) -> str:
    return HTTP_STATUS_ERROR_CODES.get(status_code, "HTTP_ERROR")


def _is_upload_staging_endpoint(path: str) -> bool:
    return (path.rstrip("/") or "/") == "/v1/uploads/staging"


def _request_body_limit_bytes(path: str) -> int:
    return MAX_UPLOAD_REQUEST_BYTES if _is_upload_staging_endpoint(path) else MAX_REQUEST_BYTES


def _request_too_large_message(path: str) -> str:
    return f"request body too large (max {_request_body_limit_bytes(path)} bytes)"


@dataclass
class _ParsedPortalUploadPayload:
    uploads: List[IncomingUpload]
    client_manifest_raw: Optional[str]

    def close(self) -> None:
        for upload in self.uploads:
            close = getattr(upload.stream, "close", None)
            if callable(close):
                close()


@dataclass
class _PortalMultipartPart:
    field_name: str
    filename: Optional[str]
    content_type: str
    charset: str
    file_stream: Any = None
    value_bytes: bytearray = dataclass_field(default_factory=bytearray)
    size_bytes: int = 0

    def close(self) -> None:
        if self.file_stream is None:
            return
        self.file_stream.close()


def _portal_upload_boundary_bytes(content_type: str) -> bytes:
    header_message = BytesParser(policy=email_policy).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    )
    if header_message.get_content_type() != "multipart/form-data":
        raise UploadStagingError(
            "invalid_content_type",
            "staged uploads require multipart/form-data",
            field="content-type",
        )
    boundary = str(header_message.get_param("boundary", header="content-type") or "").strip()
    if not boundary:
        raise UploadStagingError(
            "invalid_content_type",
            "multipart/form-data boundary is required",
            field="content-type",
        )
    return boundary.encode("utf-8")


def _portal_upload_part_headers_too_large() -> UploadStagingError:
    return UploadStagingError(
        "invalid_multipart_payload",
        f"multipart part headers exceed {PORTAL_UPLOAD_MAX_PART_HEADER_BYTES} bytes",
    )


def _parse_portal_upload_part_headers(header_bytes: bytes) -> _PortalMultipartPart:
    if len(header_bytes) > PORTAL_UPLOAD_MAX_PART_HEADER_BYTES:
        raise _portal_upload_part_headers_too_large()
    try:
        header_message = BytesParser(policy=email_policy).parsebytes(header_bytes + b"\r\n\r\n")
        content_disposition = header_message.get_content_disposition()
        field_name = str(header_message.get_param("name", header="content-disposition") or "").strip()
        filename = header_message.get_filename()
        content_type = str(header_message.get_content_type() or "")
        charset = str(header_message.get_content_charset("utf-8") or "utf-8")
    except Exception as exc:  # noqa: BLE001 - the email parser raises arbitrary errors (incl. RecursionError)
        raise UploadStagingError(
            "invalid_multipart_payload",
            "multipart part headers could not be parsed",
        ) from exc
    if content_disposition != "form-data":
        raise UploadStagingError(
            "invalid_multipart_payload",
            "multipart parts must use form-data content disposition",
        )
    if not field_name:
        raise UploadStagingError(
            "invalid_multipart_payload",
            "multipart field name is required",
        )
    if filename is not None:
        return _PortalMultipartPart(
            field_name=field_name,
            filename=str(filename or ""),
            content_type=content_type,
            charset=charset,
            file_stream=tempfile.SpooledTemporaryFile(
                max_size=min(PORTAL_UPLOAD_MAX_PART_BYTES, 1024 * 1024),
                mode="w+b",
            ),
        )
    return _PortalMultipartPart(
        field_name=field_name,
        filename=None,
        content_type=content_type,
        charset=charset,
    )


def _write_portal_multipart_part_content(part: _PortalMultipartPart, payload: bytes) -> None:
    if not payload:
        return
    part.size_bytes += len(payload)
    if part.size_bytes > PORTAL_UPLOAD_MAX_PART_BYTES:
        raise UploadStagingError(
            "multipart_part_too_large",
            "multipart field exceeds the per-part size limit",
            field=part.field_name,
            status_code=413,
        )
    if part.file_stream is not None:
        part.file_stream.write(payload)
        return
    part.value_bytes.extend(payload)


def _finalize_portal_multipart_part(
    part: _PortalMultipartPart,
    *,
    uploads: List[IncomingUpload],
    client_manifest: Optional[str],
    field_count: int,
) -> tuple[Optional[str], int]:
    if part.filename is not None:
        if part.field_name != "files":
            raise UploadStagingError(
                "unexpected_field",
                "unexpected multipart field in staged upload payload",
                field=part.field_name,
            )
        part.file_stream.seek(0)
        uploads.append(
            IncomingUpload(
                filename=part.filename,
                stream=part.file_stream,
                content_type=part.content_type,
            )
        )
        if len(uploads) > PORTAL_UPLOAD_MAX_FILES:
            raise UploadStagingError(
                "too_many_files",
                "too many upload files in staged upload payload",
                field="files",
            )
        part.file_stream = None
        return client_manifest, field_count

    field_count += 1
    if field_count > PORTAL_UPLOAD_MAX_FIELDS:
        raise UploadStagingError(
            "too_many_fields",
            "too many form fields in staged upload payload",
        )
    if part.field_name != "client_manifest":
        raise UploadStagingError(
            "unexpected_field",
            "unexpected multipart field in staged upload payload",
            field=part.field_name,
        )
    if client_manifest is not None:
        raise UploadStagingError(
            "duplicate_client_manifest",
            "client_manifest must be provided at most once",
            field="client_manifest",
        )
    try:
        client_manifest = bytes(part.value_bytes).decode(part.charset)
    except (LookupError, UnicodeDecodeError) as exc:
        raise UploadStagingError(
            "invalid_client_manifest",
            "client_manifest must be valid UTF-8 JSON",
            field="client_manifest",
        ) from exc
    return client_manifest, field_count


async def _parse_portal_upload_multipart(request: Request) -> _ParsedPortalUploadPayload:
    boundary = _portal_upload_boundary_bytes(request.headers.get("content-type", ""))
    opening_boundary = b"--" + boundary
    body_boundary = b"\r\n" + opening_boundary
    buffer = bytearray()
    state = "preamble"
    current_part: Optional[_PortalMultipartPart] = None
    uploads: List[IncomingUpload] = []
    client_manifest: Optional[str] = None
    field_count = 0

    def _cleanup() -> None:
        nonlocal current_part
        if current_part is not None:
            current_part.close()
            current_part = None
        for upload in uploads:
            close = getattr(upload.stream, "close", None)
            if callable(close):
                close()
        uploads.clear()

    def _consume_after_boundary(*, eof: bool) -> bool:
        nonlocal state
        if len(buffer) < 2:
            if eof:
                raise UploadStagingError(
                    "invalid_multipart_payload",
                    "multipart payload terminated unexpectedly",
                )
            return False
        if buffer[:2] == b"--":
            del buffer[:2]
            if buffer[:2] == b"\r\n":
                del buffer[:2]
            if buffer and bytes(buffer).strip():
                raise UploadStagingError(
                    "invalid_multipart_payload",
                    "multipart payload contains unexpected trailing bytes",
                )
            state = "done"
            return False
        if buffer[:2] != b"\r\n":
            raise UploadStagingError(
                "invalid_multipart_payload",
                "multipart payload uses an invalid boundary separator",
            )
        del buffer[:2]
        state = "headers"
        return True

    def _advance(*, eof: bool) -> None:
        nonlocal state, current_part, client_manifest, field_count
        while True:
            if state == "done":
                if buffer and bytes(buffer).strip():
                    raise UploadStagingError(
                        "invalid_multipart_payload",
                        "multipart payload contains unexpected trailing bytes",
                    )
                return

            if state == "preamble":
                boundary_index = buffer.find(opening_boundary)
                if boundary_index < 0:
                    if eof:
                        raise UploadStagingError(
                            "invalid_multipart_payload",
                            "staged upload payload must be a valid multipart form submission",
                        )
                    trim_bytes = max(0, len(buffer) - (len(opening_boundary) + 4))
                    if trim_bytes:
                        del buffer[:trim_bytes]
                    return
                del buffer[: boundary_index + len(opening_boundary)]
                state = "after_boundary"
                continue

            if state == "after_boundary":
                if not _consume_after_boundary(eof=eof):
                    return
                continue

            if state == "headers":
                header_index = buffer.find(b"\r\n\r\n")
                if header_index > PORTAL_UPLOAD_MAX_PART_HEADER_BYTES or (
                    header_index < 0 and len(buffer) > PORTAL_UPLOAD_MAX_PART_HEADER_BYTES + 3
                ):
                    raise _portal_upload_part_headers_too_large()
                if header_index < 0:
                    if eof:
                        raise UploadStagingError(
                            "invalid_multipart_payload",
                            "multipart part headers terminated unexpectedly",
                        )
                    return
                current_part = _parse_portal_upload_part_headers(bytes(buffer[:header_index]))
                del buffer[: header_index + 4]
                state = "body"
                continue

            if state == "body":
                assert current_part is not None
                boundary_index = buffer.find(body_boundary)
                if boundary_index < 0:
                    if eof:
                        raise UploadStagingError(
                            "invalid_multipart_payload",
                            "multipart payload terminated before the closing boundary",
                        )
                    flush_limit = len(buffer) - (len(body_boundary) + 4)
                    if flush_limit > 0:
                        _write_portal_multipart_part_content(current_part, bytes(buffer[:flush_limit]))
                        del buffer[:flush_limit]
                    return

                _write_portal_multipart_part_content(current_part, bytes(buffer[:boundary_index]))
                del buffer[: boundary_index + len(body_boundary)]
                client_manifest, field_count = _finalize_portal_multipart_part(
                    current_part,
                    uploads=uploads,
                    client_manifest=client_manifest,
                    field_count=field_count,
                )
                current_part = None
                state = "after_boundary"
                continue

            raise UploadStagingError(
                "invalid_multipart_payload",
                "multipart payload entered an invalid parser state",
            )

    try:
        async for chunk in request.stream():
            if chunk:
                buffer.extend(chunk)
            _advance(eof=False)
        _advance(eof=True)
    except BaseException:
        _cleanup()
        raise

    return _ParsedPortalUploadPayload(uploads=uploads, client_manifest_raw=client_manifest)


def _public_http_error_message(status_code: int, path: str = "") -> str:
    if status_code == 413:
        return _request_too_large_message(path)
    return PUBLIC_HTTP_ERROR_MESSAGES.get(status_code, "request failed")


async def _cleanup_expired_jobs(
    now: float,
    *,
    force: bool = True,
    scan_limit: Optional[int] = JOB_CLEANUP_SCAN_LIMIT,
) -> None:
    global _LAST_REQUEST_JOB_CLEANUP_AT

    if not force:
        if now - _LAST_REQUEST_JOB_CLEANUP_AT < JOB_REQUEST_CLEANUP_MIN_INTERVAL_SECONDS:
            return
        _LAST_REQUEST_JOB_CLEANUP_AT = now

    try:
        # Request-path cleanup is deliberately best-effort and bounded so a
        # read/create request cannot turn into an unbounded table scan. The
        # periodic cleanup loop calls this with ``scan_limit=None`` and is the
        # durable reclamation guarantee for rows outside this first page.
        records, _ = await _job_repository().list(limit=scan_limit)
    except Exception:  # noqa: BLE001 - cleanup must not break request handling
        LOGGER.exception("job repository cleanup scan failed")
        return

    for record in records:
        job = _overlay_runtime_state(_job_from_record(record), JOBS.get(record.id))
        if (
            job.finished_at is not None
            and now - job.finished_at >= JOB_RETENTION_SECONDS
            and not _job_has_undeleted_artifacts(job)
        ):
            try:
                await _job_repository().delete(job.id)
                await forget_review_for_job(sys.modules[__name__], job)
            except Exception:  # noqa: BLE001 - one failed cleanup must not block others
                LOGGER.exception("job repository cleanup delete failed for %s", job.id)
                continue
            JOBS.pop(job.id, None)
            EVENT_SUBSCRIBERS.pop(job.id, None)
            _LAST_EVENT_PERSISTED_AT.pop(job.id, None)
            try:
                # Replay history must not outlive its job: the memory
                # repository's delete does not cascade to the event store.
                await _job_event_store().purge(job.id)
            except Exception:  # noqa: BLE001 - one failed cleanup must not block others
                LOGGER.exception("job event purge failed for %s", job.id)


def _job_has_undeleted_artifacts(job: "Job") -> bool:
    return _artifact_deletion_unconfirmed(job) or (bool(_artifact_known_relative_paths(job)) and not _artifacts_deleted(job))


def _artifact_deletion_unconfirmed(job: "Job") -> bool:
    lifecycle = job.artifacts.get(_ARTIFACT_LIFECYCLE_KEY) if isinstance(job.artifacts, dict) else None
    if not isinstance(lifecycle, dict):
        return False
    status = lifecycle.get("deletion_status")
    # deleted_at revokes reader visibility before physical deletion. Retain the
    # durable projection needed to record/retry deletion, even without items.
    return status in ("pending", "failed") or (_uses_dispatch_authority() and _artifacts_deleted(job) and status != "deleted")


# Job ids whose runner (subprocess plus artifact finalisation) is executing in
# this process, with a count so overlapping runs of one id stay registered.
_LOCAL_RUNNER_JOB_IDS: Dict[str, int] = {}


def _job_artifacts_finalized(job: Job) -> bool:
    """Return True once no runner can still be indexing/mirroring artifacts.

    The runner writes (and persists) the terminal ``state`` first, then indexes
    and mirrors artifacts, and only then stamps ``finished_at``. Artifact
    deletion and retention must wait for that; otherwise a delete accepted in
    the window finds nothing indexed and the finaliser mirrors every file
    afterwards.

    A terminal job without ``finished_at`` is therefore held back only while
    its runner is live in this process. If the process died or was shut down
    inside the window, the durable row keeps the terminal state with no
    ``finished_at`` and nothing will ever stamp it (restart recovery only
    sweeps active states): such a row must stay deletable and subject to
    retention, as it was before the window was closed.
    """
    if job.state not in _TERMINAL_JOB_STATES:
        return False
    return job.finished_at is not None or job.id not in _LOCAL_RUNNER_JOB_IDS


def _artifact_retention_due(job: Job, now: float) -> bool:
    if not _job_artifacts_finalized(job):
        return False
    unconfirmed = _artifact_deletion_unconfirmed(job)
    if _artifacts_deleted(job) and not unconfirmed:
        return False
    if not unconfirmed and not _artifact_known_relative_paths(job):
        return False
    lifecycle = _ensure_artifact_lifecycle(job, backend=job.artifact_store_backend)
    expires_at = lifecycle.get("expires_at")
    return isinstance(expires_at, (int, float)) and float(expires_at) <= now


class _AmbiguousLegacyArtifactOwnership(ValueError):
    """Legacy inventory cannot attribute files to one of the overlapping runs."""


async def _require_unambiguous_legacy_artifact_deletion(
    job: Job, retained: Optional[Tuple[List[JobRecord], int]] = None
) -> Optional[Tuple[Path, List[JobRecord]]]:
    if (job.started_at is None and job.state in _UNLAUNCHED_JOB_STATES) or not _artifact_known_relative_paths(job):
        return None
    output_dir = _job_output_dir(job)
    if output_dir is None:
        return None
    try:
        records, total = retained if retained is not None else await _job_repository().list(limit=None)
        if len(records) != total:
            raise _JobRepositoryUnavailable("legacy artifact ownership scan incomplete")
    except _JobRepositoryUnavailable:
        raise
    except Exception as exc:
        raise _JobRepositoryUnavailable("legacy artifact ownership scan failed") from exc
    _check_legacy_artifact_output_overlap(job, output_dir, chain(records, JOBS.values()))
    return output_dir, records


def _check_legacy_artifact_output_overlap(job: Job, output_dir: Path, peers: Iterable[Job | JobRecord]) -> None:
    # Retained rows cover other processes and restarts. Also inspect the runtime
    # view in case the runner start has not reached the repository yet.
    for peer in peers:
        if peer.id == job.id or (peer.started_at is None and peer.state in {"canceled", "worker_lost"}):
            continue
        if peer.state not in ACTIVE_JOB_STATES:
            if job.finished_at is not None and peer.started_at is not None and job.finished_at < peer.started_at:
                continue
            if peer.finished_at is not None and job.started_at is not None and peer.finished_at < job.started_at:
                continue
        requested = _job_requested_output_dir(peer)
        if not requested:
            continue
        try:
            # Inspect identity even if the peer's historical root is outside
            # today's allowlist. This grants no authority over that path.
            peer_output = _portal_path_security._resolve_untrusted_request_path(requested, repo_root=REPO_ROOT)
        except (OSError, RuntimeError, ValueError) as exc:
            raise _AmbiguousLegacyArtifactOwnership("legacy peer output identity is unavailable") from exc
        if output_dir.is_relative_to(peer_output) or peer_output.is_relative_to(output_dir):
            raise _AmbiguousLegacyArtifactOwnership("legacy jobs share an overlapping output directory and run window")


def _delete_legacy_job_artifact_files(
    job: Job,
    ownership: Optional[Tuple[Path, List[JobRecord]]],
    runtime_peers: Tuple[Job, ...],
) -> int:
    if ownership is None:
        return 0
    checked_root, records = ownership
    output_dir = _job_output_dir(job)
    if output_dir != checked_root:
        raise _AmbiguousLegacyArtifactOwnership("legacy output identity changed before deletion")
    if not checked_root.is_dir():
        return 0
    _check_legacy_artifact_output_overlap(job, checked_root, chain(records, runtime_peers))

    if not job.artifact_lookup:
        _hydrate_artifact_lookup_from_items(job)

    candidates: Dict[str, Path] = dict(job.artifact_lookup)
    for relative_path in _artifact_known_relative_paths(job):
        if relative_path in candidates:
            continue
        try:
            normalized = _normalize_artifact_relative_path(relative_path)
        except (
            InvalidArtifactPathError,
            AbsoluteArtifactPathError,
            ArtifactPathOutsideJobOutputDirError,
            ArtifactPathValidationError,
        ):
            continue
        candidates[normalized] = Path(output_dir) / Path(*PurePosixPath(normalized).parts)

    # The inventory is not proof of ownership: it may predate run-bound indexing,
    # and a later run or the operator may have replaced a listed file since. Only
    # unlink what was created or changed while this job's own runner was alive.
    not_before, not_after = _job_run_window(job)
    deleted = 0
    preserved = 0
    seen: set[Path] = set()
    for candidate in candidates.values():
        _, resolved_artifact, _ = _validate_resolved_job_artifact_path(job, candidate)
        if resolved_artifact in seen:
            continue
        seen.add(resolved_artifact)
        try:
            metadata = resolved_artifact.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise ArtifactPathValidationError("artifact_path_not_file")
        changed_at = max(metadata.st_mtime, metadata.st_ctime)
        if (not_before is not None and changed_at < not_before) or (not_after is not None and changed_at > not_after):
            preserved += 1
            continue
        resolved_artifact.unlink()
        deleted += 1
    if preserved:
        LOGGER.warning(
            "artifact deletion for job %s preserved %d listed file(s) that its run did not produce",
            job.id,
            preserved,
        )
    return deleted


async def _delete_job_artifacts_for_job(
    job: Job,
    *,
    reason: str,
    fail_closed_on_repository: bool = False,
    retained: Optional[Tuple[List[JobRecord], int]] = None,
) -> Optional[int]:
    if _uses_dispatch_authority():
        try:
            records = get_operational_record_store()
            locator = await records.get_locator(job.id)
            if locator is None:
                raise _JobRepositoryUnavailable("missing dispatch authority")
            await records.revoke_generation(job.id, locator.tenant_id, reason=reason)
        except Exception as exc:
            raise _JobRepositoryUnavailable("generation revocation unavailable") from exc
        count = None
        backend = os.getenv("TP_ARTIFACT_STORE", "local")
        try:
            store = _artifact_store()
            backend = store.backend
            count = await store.delete(job.id)
            await cleanup_terminal_generation(record_store=records, artifact_store=store, job_id=job.id)
        except Exception:
            count = None
            LOGGER.exception("physical generation or owned attempt deletion failed for %s", job.id)
        try:
            job.artifacts = await records.record_generation_deletion(
                job.id, locator.tenant_id, count=count, reason=reason, backend=backend
            )
        except Exception as exc:
            raise _JobRepositoryUnavailable("generation deletion record unavailable") from exc
        await _flush_operational_outbox_best_effort()
        return count
    ownership = await _require_unambiguous_legacy_artifact_deletion(job, retained)
    try:
        store = _artifact_store()
    except Exception as exc:  # noqa: BLE001 - callers surface this as 503
        lifecycle = _ensure_artifact_lifecycle(job, backend=os.getenv("TP_ARTIFACT_STORE", "local"))
        LOGGER.exception("artifact store unavailable while deleting artifacts for job %s", job.id)
        lifecycle.update(
            {
                "deletion_status": "failed",
                "deletion_error": "artifact_store_unavailable",
                "deletion_reason": reason,
            }
        )
        await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
        return None

    lifecycle = _ensure_artifact_lifecycle(job, backend=store.backend)
    try:
        store_deleted_count = await store.delete(_artifact_storage_job_id(job))
        legacy_deleted_count = await asyncio.to_thread(_delete_legacy_job_artifact_files, job, ownership, tuple(JOBS.values()))
    except _AmbiguousLegacyArtifactOwnership:
        raise
    except Exception as exc:  # noqa: BLE001 - cleanup/deletion must be observable and non-fatal
        lifecycle.update(
            {
                "deletion_status": "failed",
                "deletion_error": "artifact_deletion_failed",
                "deletion_reason": reason,
            }
        )
        LOGGER.exception("artifact deletion failed for job %s", job.id)
        await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
        await _publish_event(
            job.id,
            "artifact_deletion_failed",
            {
                "id": job.id,
                "reason": reason,
                "error": "artifact_deletion_failed",
                "artifact_store_backend": store.backend,
            },
        )
        return None

    deleted_count = max(store_deleted_count, legacy_deleted_count)
    now = _now()
    lifecycle.update(
        {
            "deleted_at": now,
            "deleted_count": deleted_count,
            "legacy_deleted_count": legacy_deleted_count,
            "store_deleted_count": store_deleted_count,
            "deletion_status": "deleted",
            "deletion_reason": reason,
            "artifact_store_backend": store.backend,
        }
    )
    lifecycle.pop("deletion_error", None)
    job.artifact_store_mirrored = False
    await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
    await _publish_event(
        job.id,
        "artifact_deleted",
        {
            "id": job.id,
            "reason": reason,
            "deleted_count": deleted_count,
            "legacy_deleted_count": legacy_deleted_count,
            "store_deleted_count": store_deleted_count,
            "artifact_store_backend": store.backend,
        },
    )
    return deleted_count


async def _cleanup_expired_job_artifacts(
    now: float,
    *,
    scan_limit: Optional[int] = JOB_CLEANUP_SCAN_LIMIT,
) -> None:
    try:
        # Bounded request-path sweeps are only opportunistic. The periodic
        # cleanup loop invokes this with ``scan_limit=None`` so old artifact
        # rows are not permanently starved by repository ordering.
        retained = await _job_repository().list(limit=scan_limit)
        records, _ = retained
    except Exception:  # noqa: BLE001 - cleanup must not break request handling
        LOGGER.exception("job artifact retention scan failed")
        return

    for record in records:
        try:
            job = _overlay_runtime_state(_job_from_record(record), JOBS.get(record.id))
            if not _artifact_retention_due(job, now):
                continue
            if _uses_dispatch_authority() and await get_operational_record_store().is_legacy_retention_job(job.id):
                LOGGER.info(
                    "artifact retention preserved legacy job %s without dispatch authority; migration required", job.id
                )
                continue
            deleted = await _delete_job_artifacts_for_job(job, reason="retention_expired", retained=retained)
        except _AmbiguousLegacyArtifactOwnership:
            LOGGER.info("artifact retention preserved legacy job %s because output ownership is ambiguous", record.id)
            continue
        except Exception:  # noqa: BLE001 - one authority/store failure must not starve later jobs
            LOGGER.exception("artifact retention cleanup failed for job %s", record.id)
            continue
        if deleted is None:
            LOGGER.warning("retention cleanup could not delete artifacts for job %s", job.id)


async def _active_job_count() -> int:
    return await _job_repository().count_active()


def _cleanup_rate_limit_buckets(now: float) -> None:
    if RATE_LIMIT_PER_MINUTE <= 0:
        return

    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    stale_ips: List[str] = []
    for client_ip, timestamps in RATE_LIMIT_BUCKETS.items():
        while timestamps and timestamps[0] < cutoff:
            timestamps.popleft()
        if not timestamps:
            stale_ips.append(client_ip)
    for client_ip in stale_ips:
        RATE_LIMIT_BUCKETS.pop(client_ip, None)


def _add_staged_input_dir(retained: set[str], job: Job) -> None:
    from transformation_portal.orchestrator.upload_receipts import upload_source_paths

    retained.update(
        str(path)
        for path in upload_source_paths(job.request, job.effective_request, upload_read_base=REPO_ROOT, retention_only=True)
    )


async def _retained_staged_input_dirs() -> Optional[set[str]]:
    retained: set[str] = set()
    try:
        for job in list(JOBS.values()):
            _add_staged_input_dir(retained, job)
        records, _ = await _job_repository().list(limit=None)
        for record in records:
            job = _overlay_runtime_state(_job_from_record(record), JOBS.get(record.id))
            _add_staged_input_dir(retained, job)
    except Exception:  # noqa: BLE001 - incomplete retained scans must prevent cleanup
        LOGGER.exception("retained upload scan failed")
        return None
    return retained


async def _cleanup_expired_upload_batches(now: float) -> None:
    try:
        upload_root = _resolved_portal_upload_root()
    except _PortalValidationReasonError:
        LOGGER.warning("Skipping staged upload cleanup because TP_PORTAL_UPLOAD_ROOT is outside allowed input roots")
        return

    retained_input_dirs = await _retained_staged_input_dirs()
    if retained_input_dirs is None:
        LOGGER.warning("Skipping staged upload cleanup because retained job inputs could not be scanned")
        return

    removed = cleanup_expired_batches(
        upload_root,
        now=now,
        ttl_seconds=PORTAL_UPLOAD_TTL_SECONDS,
        retained_input_dirs=retained_input_dirs,
    )
    if os.getenv("TP_ORCHESTRATOR_STATE_BACKEND", "memory").strip().lower() == "postgres":
        try:
            from transformation_portal.ingest.upload_recovery import cleanup_correlated_batches

            removed.extend(await cleanup_correlated_batches(_upload_receipt_store(), upload_root, now, retained_input_dirs))
        except Exception:
            # Ledger-marked batches never enter legacy filesystem cleanup.
            LOGGER.exception("Correlated upload cleanup unavailable; ownership remains fenced")
    if removed:
        LOGGER.info("Removed %d expired staged upload batches", len(removed))


async def _cleanup_loop() -> None:
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        try:
            now = _now()
            await _cleanup_expired_job_artifacts(now, scan_limit=None)
            await _cleanup_expired_jobs(now, scan_limit=None)
            await _cleanup_expired_upload_batches(now)
            _cleanup_rate_limit_buckets(now)
        except Exception:  # noqa: BLE001 - keep future cleanup intervals alive; cancellation propagates
            LOGGER.exception("periodic cleanup iteration failed")


def _pick(args: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = args.get(key)
        if value is not None:
            return value
    return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


_extract_progress_percent = _execution_process._extract_progress_percent


# Secret-shaped substrings we refuse to persist in runner logs or forward over
# SSE. These are intentionally conservative: the runner environment is already
# sanitized, but third-party tools and misconfigured callers can still echo
# credentials into stdout (e.g. HTTP tracing, library debug output).
_redact_log_line = _execution_process._redact_log_line


def _canonical_depth_backend(value: Any) -> str:
    backend = str(value or "").strip().lower()
    if not backend:
        return ""
    return DEPTH_BACKEND_ALIASES.get(backend, backend)


def _portal_da3_model_key_for_registry_key(registry_key: str) -> str:
    return PORTAL_DA3_MODEL_KEY_BY_REGISTRY_KEY.get(registry_key, registry_key)


def _canonical_da3_model_key(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return PORTAL_DEFAULT_DA3_MODEL_KEY
    registry_key = resolve_registry_key(raw)
    if registry_key is None or registry_key not in PORTAL_DA3_MODEL_KEY_BY_REGISTRY_KEY:
        return ""
    return _portal_da3_model_key_for_registry_key(registry_key)


def _da3_model_spec_for_portal_key(model_key: str) -> Optional[Any]:
    if not model_key:
        return None
    spec = resolve_model_spec(model_key)
    if spec is None or getattr(spec, "family", "") != "da3":
        return None
    return spec


def _lux_da3_model_options() -> List[Dict[str, Any]]:
    options: List[Dict[str, Any]] = []
    for spec in visible_cli_model_specs():
        if getattr(spec, "family", "") != "da3":
            continue
        value = _portal_da3_model_key_for_registry_key(str(spec.key))
        usage_class = getattr(getattr(spec, "usage_class", None), "value", getattr(spec, "usage_class", "unknown"))
        requires_non_commercial = bool(getattr(spec, "requires_non_commercial_ok", False))
        options.append(
            {
                "value": value,
                "canonical_key": spec.key,
                "label": "DA3 Research" if requires_non_commercial else "DA3 Metric",
                "repo_id": spec.repo_id,
                "license_id": spec.license_id,
                "usage_class": str(usage_class),
                "requires_non_commercial_ok": requires_non_commercial,
                "policy_posture": "research_only" if requires_non_commercial else "commercial_ok",
            }
        )
    return options


def _preset_descriptor(pipeline: str, preset_name: str) -> Optional[Dict[str, Any]]:
    presets = PRESET_CATALOG.get(pipeline) or []
    for preset in presets:
        if str(preset.get("name") or "") == str(preset_name or ""):
            return preset
    return None


def _allowed_preset_names(pipeline: str) -> set[str]:
    presets = PRESET_CATALOG.get(pipeline) or []
    names = {str(entry.get("name") or "").strip() for entry in presets if entry.get("name")}
    if pipeline == "lux-depth-v3":
        names.add("custom")
    return names


def _portal_issue(
    field: str,
    code: str,
    message: str,
    *,
    suggestion: str = "",
) -> Dict[str, Any]:
    issue = {
        "field": field,
        "code": code,
        "message": message,
    }
    if suggestion:
        issue["suggestion"] = suggestion
    return issue


def _portal_soft_cpu_worker_cap() -> int:
    return max(2, min(32, os.cpu_count() or 8))


def _portal_soft_gpu_worker_cap() -> int:
    return 4


def _portal_is_token(value: str) -> bool:
    return bool(PORTAL_EVENT_TOKEN_RE.fullmatch(str(value or "").strip().lower()))


def _portal_estimate_band(score: int) -> str:
    if score <= 1:
        return "low"
    if score == 2:
        return "medium"
    return "high"


def _portal_reason_code(value: Any) -> str:
    raw = str(value or "").strip()
    if raw in VALIDATION_REASON_CODES:
        return VALIDATION_REASON_CODES[raw]
    token = raw.lower()
    if _portal_is_token(token):
        return token
    return "invalid_request"


def _portal_safe_error_message(reason: str, *, field: str = "payload") -> str:
    return PORTAL_SAFE_ERROR_MESSAGES.get(reason, f"{field} contains invalid values.")


def _portal_issue_public_message(issue: Any, *, field: str = "payload") -> str:
    issue_dict = issue if isinstance(issue, dict) else {}
    reason = _portal_reason_code(issue_dict.get("code"))
    message = _portal_safe_error_message(reason, field=field)
    generic_message = f"{field} contains invalid values."
    if message != generic_message:
        return message

    issue_message = issue_dict.get("message")
    if not isinstance(issue_message, str):
        return message
    text = issue_message.strip()
    if not text or len(text) > 300:
        return message
    if "\n" in text or "\r" in text or "\x00" in text:
        return message
    return text


def _job_create_validation_error_response(exc: ValidationError) -> JSONResponse:
    errors = exc.errors()
    first_error: Mapping[str, Any] = errors[0] if errors else {}
    location = first_error.get("loc") if isinstance(first_error, dict) else None
    field = "payload"
    if isinstance(location, (list, tuple)) and location:
        field = ".".join(str(part) for part in location if part != "body") or "payload"
    reason = "required" if first_error.get("type") == "missing" else "invalid_request"
    return _error_response(
        400,
        code="INVALID_ARGUMENT",
        message=_portal_safe_error_message(reason, field=field),
        details={"field": field, "reason": reason},
    )


def _validated_job_create_request(payload: Dict[str, Any]) -> JobCreateRequest | JSONResponse:
    try:
        return JobCreateRequest.model_validate(payload)
    except ValidationError as exc:
        return _job_create_validation_error_response(exc)


def _portal_next_best_action_label(field: Any, default: str) -> str:
    field_name = str(field or "").strip().replace("_", " ")
    if not field_name or field_name == "payload":
        return default
    return f"Resolve {field_name}"


def _portal_next_best_action_detail(issue: Mapping[str, Any], fallback: str) -> str:
    message = str(issue.get("message") or fallback).strip()
    suggestion = str(issue.get("suggestion") or "").strip()
    if suggestion and suggestion not in message:
        message = f"{message} {suggestion}".strip()
    return message or fallback


def _preview_next_best_action(
    *,
    pipeline: str,
    errors: List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
    readiness_snapshot: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    raw_readiness_issues = readiness_snapshot.get("missing_prerequisites") if readiness_snapshot is not None else None
    readiness_issues = raw_readiness_issues if isinstance(raw_readiness_issues, list) else []
    blocked_issue = next(
        (
            issue
            for issue in readiness_issues
            if isinstance(issue, Mapping) and str(issue.get("severity") or "").strip().lower() == "blocked"
        ),
        None,
    )
    readiness_warning = next(
        (
            issue
            for issue in readiness_issues
            if isinstance(issue, Mapping) and str(issue.get("severity") or "").strip().lower() != "blocked"
        ),
        None,
    )

    if errors:
        issue = errors[0] if isinstance(errors[0], Mapping) else {}
        field = str(issue.get("field") or "").strip()
        return {
            "action": "resolve_validation_error",
            "field": field,
            "label": _portal_next_best_action_label(field, "Resolve configuration issue"),
            "detail": _portal_next_best_action_detail(issue, "Resolve the current configuration issue before dispatch."),
            "tone": "blocked",
        }

    if blocked_issue is not None:
        field = str(blocked_issue.get("field") or "").strip()
        return {
            "action": "resolve_readiness",
            "field": field,
            "label": _portal_next_best_action_label(field, "Resolve readiness prerequisite"),
            "detail": _portal_next_best_action_detail(
                blocked_issue,
                "A dispatch prerequisite is still missing.",
            ),
            "tone": "blocked",
        }

    if warnings:
        issue = warnings[0] if isinstance(warnings[0], Mapping) else {}
        field = str(issue.get("field") or "").strip()
        return {
            "action": "review_warning",
            "field": field,
            "label": _portal_next_best_action_label(field, "Review warning before dispatch"),
            "detail": _portal_next_best_action_detail(issue, "Review the current warning before dispatch."),
            "tone": "warning",
        }

    if readiness_warning is not None:
        field = str(readiness_warning.get("field") or "").strip()
        return {
            "action": "review_readiness_warning",
            "field": field,
            "label": _portal_next_best_action_label(field, "Review readiness warning"),
            "detail": _portal_next_best_action_detail(
                readiness_warning,
                "Review the current readiness warning before dispatch.",
            ),
            "tone": "warning",
        }

    canonical_command = (
        str(readiness_snapshot.get("canonical_command") or "").strip() if isinstance(readiness_snapshot, Mapping) else ""
    )
    if pipeline == "lux-depth-v3":
        return {
            "action": "dispatch_ready",
            "field": "run_job",
            "label": "Execute the Lux run",
            "detail": "Preview-backed validation is ready. Review the expected outputs and dispatch when satisfied.",
            "tone": "ready",
        }
    if pipeline in MANAGED_PHOTOGRAPHY_PIPELINES:
        version = "V6" if pipeline == "lux-depth-v6" else "V5"
        return {
            "action": "dispatch_ready",
            "field": "run_job",
            "label": "Dispatch Lux Depth Unified" if pipeline == "lux-depth" else f"Dispatch LuxDepth{version} photography",
            "detail": "Preview-backed validation is ready. Review the expected outputs and dispatch when satisfied.",
            "tone": "ready",
        }
    command_detail = (
        f"Canonical command {canonical_command} is ready. Review the expected outputs and dispatch when satisfied."
        if canonical_command
        else "Archive readiness is clear. Review the expected outputs and dispatch when satisfied."
    )
    return {
        "action": "dispatch_ready",
        "field": "run_job",
        "label": "Dispatch the archive stage",
        "detail": command_detail,
        "tone": "ready",
    }


class _PortalValidationReasonError(ValueError):
    def __init__(self, message: str, *, reason: Optional[str] = None) -> None:
        cleaned_message = str(message or "").strip() or "invalid request"
        self.reason = _portal_reason_code(reason or cleaned_message)
        super().__init__(cleaned_message)


def _portal_reason_from_exception(exc: BaseException, *, default: str = "invalid_request") -> str:
    if isinstance(exc, _PortalValidationReasonError):
        return exc.reason
    return default


def _portal_payload_has_any_key(payload: Any, keys: Tuple[str, ...]) -> bool:
    if not isinstance(payload, dict):
        return False
    return any(key in payload for key in keys)


def _parse_lux_output_bit_depth(value: Any) -> int:
    """Parse the bounded portal/API representation without numeric truncation."""

    if isinstance(value, bool):
        raise ValueError("Output bit depth must be 8 or 16.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip() in {"8", "16"}:
        parsed = int(value.strip())
    else:
        raise ValueError("Output bit depth must be 8 or 16.")
    if parsed not in {8, 16}:
        raise ValueError("Output bit depth must be 8 or 16.")
    return parsed


def _adapt_deprecated_lux_output_args(
    request_args: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Accept legacy output keys through the next major release, but ignore them."""
    adapted = dict(request_args)
    warnings: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    messages = {
        "emit_marketing": "emit_marketing is deprecated and ignored; no marketing artifact is produced.",
        "emit_report": ("emit_report is deprecated and ignored; the combined processing manifest is always emitted."),
    }
    for field_name, aliases in LUX_DEPRECATED_OUTPUT_FIELD_ALIASES.items():
        if _portal_payload_has_any_key(request_args, aliases):
            warnings.append(
                _portal_issue(
                    field_name,
                    "deprecated_output_flag",
                    messages[field_name],
                    suggestion=(
                        f"Remove {field_name} from saved profiles and requests; compatibility support ends "
                        "at the next major release."
                    ),
                )
            )
        for alias in aliases:
            adapted.pop(alias, None)

    used_bit_depth_aliases: List[str] = []
    legacy_16 = False
    for field_name, aliases in LUX_DEPRECATED_BIT_DEPTH_ALIASES.items():
        # A null alias means the caller omitted the legacy field (same
        # None-skipping contract as _pick and EnhanceConfig's alias shims);
        # only non-null values count as supplied.
        matching = [alias for alias in aliases if request_args.get(alias) is not None]
        if matching:
            used_bit_depth_aliases.append(field_name)
            legacy_16 = legacy_16 or any(_as_bool(request_args[alias], default=False) for alias in matching)
        for alias in aliases:
            adapted.pop(alias, None)
    if used_bit_depth_aliases:
        warnings.append(
            _portal_issue(
                "output_bit_depth",
                "deprecated_output_flag",
                f"{', '.join(used_bit_depth_aliases)} is deprecated; use output_bit_depth=16. "
                "The aliases select encoding depth and do not create separate deliverables.",
                suggestion="Remove the deprecated aliases before the next major release.",
            )
        )

    canonical_raw = _pick(request_args, "output_bit_depth", "outputBitDepth", default=None)
    canonical_explicit = canonical_raw is not None
    try:
        canonical_depth = _parse_lux_output_bit_depth(canonical_raw) if canonical_explicit else None
    except ValueError:
        canonical_depth = None
    if legacy_16 and canonical_explicit and canonical_depth == 8:
        errors.append(
            _portal_issue(
                "output_bit_depth",
                "conflicting_output_bit_depth",
                "output_bit_depth=8 conflicts with a truthy deprecated 16-bit alias.",
                suggestion="Remove the alias or set output_bit_depth to 16.",
            )
        )
    elif used_bit_depth_aliases and not canonical_explicit:
        adapted["output_bit_depth"] = 16 if legacy_16 else 8
    adapted.pop("outputBitDepth", None)
    if canonical_explicit:
        adapted["output_bit_depth"] = canonical_raw
    return adapted, warnings, errors


def _portal_inactive_reconstruction_field_value(
    request_args: Dict[str, Any],
    defaults: Dict[str, Any],
    field_name: str,
    value: Any,
) -> Optional[Dict[str, Any]]:
    if value in (None, "", False):
        return None
    aliases = LUX_RECONSTRUCTION_FIELD_ALIASES.get(field_name, (field_name,))
    explicit = _portal_payload_has_any_key(request_args, aliases)
    default_value = defaults.get(field_name)
    if not explicit and value == default_value:
        return None
    if explicit and value == default_value:
        return None
    return {
        "field": field_name,
        "value": value,
        "reason": "enable_reconstruction_disabled",
        "message": "Preserved for later, but ignored while reconstruction is off.",
    }


def _format_argv_preview(argv: List[str]) -> str:
    return " ".join(shlex.quote(str(token)) for token in argv)


def _lux_portal_defaults(args: Dict[str, Any]) -> Dict[str, Any]:
    preset_name = str(
        _pick(args, "preset", default=LUX_PORTAL_DEFAULT_ARGS["preset"]) or LUX_PORTAL_DEFAULT_ARGS["preset"]
    ).strip()
    defaults = dict(LUX_PORTAL_DEFAULT_ARGS)
    descriptor = _preset_descriptor("lux-depth-v3", preset_name)
    if descriptor is not None:
        recommended = descriptor.get("recommended_args")
        if isinstance(recommended, dict):
            defaults.update(recommended)
    defaults["preset"] = preset_name or str(defaults["preset"])
    return defaults


def _normalize_optional_positive_int(
    value: Any,
    field: str,
    errors: List[Dict[str, Any]],
) -> Optional[int]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be an integer greater than or equal to 1.",
                suggestion="Use Auto or enter an integer greater than or equal to 1.",
            )
        )
        return None
    if parsed < 1:
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be greater than or equal to 1.",
                suggestion="Use Auto or enter an integer greater than or equal to 1.",
            )
        )
        return None
    return parsed


def _normalize_optional_non_negative_int(
    value: Any,
    field: str,
    errors: List[Dict[str, Any]],
) -> Optional[int]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be an integer greater than or equal to 0.",
            )
        )
        return None
    if parsed < 0:
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be greater than or equal to 0.",
            )
        )
        return None
    return parsed


def _normalize_optional_probability(
    value: Any,
    field: str,
    errors: List[Dict[str, Any]],
) -> Optional[float]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be a number in the range [0, 1].",
            )
        )
        return None
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        errors.append(
            _portal_issue(
                field,
                f"invalid_{field}",
                f"{field} must be in the range [0, 1].",
            )
        )
        return None
    return parsed


def _normalize_portal_path_arg(
    value: Any,
    field: str,
    allowed_roots: List[Path],
    errors: List[Dict[str, Any]],
    *,
    required: bool = False,
    must_exist: bool = False,
    must_be_file: bool = False,
    must_be_dir: bool = False,
) -> str:
    text = str(value or "").strip()
    if not text:
        if required:
            errors.append(
                _portal_issue(
                    field,
                    "required",
                    f"{field} is required.",
                    suggestion=f"Provide a valid {field} within the allowed workspace roots.",
                )
            )
        return ""
    if text.startswith("~") or "\x00" in text:
        errors.append(
            _portal_issue(
                field,
                "invalid_path_value",
                f"{field} contains an invalid path value.",
                suggestion=(
                    f"Choose a valid {field} path under the configured repository or temp roots "
                    f"without invalid characters or path expansion syntax."
                ),
            )
        )
        return ""
    try:
        resolved_path = _resolve_allowed_request_path(text, allowed_roots)
    except ValueError as exc:
        reason = _portal_reason_from_exception(exc, default="invalid_path_value")
        del exc
        if reason == "path_outside_allowed_roots":
            errors.append(
                _portal_issue(
                    field,
                    "path_outside_allowed_roots",
                    f"{field} must stay within the allowed workspace roots.",
                    suggestion=f"Choose a {field} path under the configured repository or temp roots.",
                )
            )
        else:
            errors.append(
                _portal_issue(
                    field,
                    "invalid_path_value",
                    f"{field} contains an invalid path value.",
                    suggestion=(
                        f"Choose a valid {field} path under the configured repository or temp roots "
                        f"without invalid characters or path expansion syntax."
                    ),
                )
            )
        return ""
    trusted_entry: Optional[Path] = None
    if must_exist or must_be_file or must_be_dir:
        trusted_entry = _trusted_allowed_entry(resolved_path, allowed_roots)
    if must_exist and trusted_entry is None:
        errors.append(
            _portal_issue(
                field,
                "missing",
                f"{field} does not exist.",
                suggestion=f"Choose an existing {field} under the configured repository or temp roots.",
            )
        )
        return ""
    if must_be_file and trusted_entry is not None and not trusted_entry.is_file():
        errors.append(
            _portal_issue(
                field,
                "not_a_file",
                f"{field} must be a file.",
                suggestion=f"Choose a file path for {field} under the configured repository or temp roots.",
            )
        )
        return ""
    if must_be_dir and trusted_entry is not None and not trusted_entry.is_dir():
        errors.append(
            _portal_issue(
                field,
                "not_a_directory",
                f"{field} must be a directory.",
                suggestion=f"Choose a directory path for {field} under the configured repository or temp roots.",
            )
        )
        return ""
    display_path = trusted_entry if trusted_entry is not None else resolved_path
    return _normalize_repo_relative_display_path(text, display_path)


def _preview_path_errors_by_field(issues: Optional[List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for issue in issues or []:
        if not isinstance(issue, dict):
            continue
        field_name = str(issue.get("field") or "").strip()
        if not field_name:
            continue
        grouped.setdefault(field_name, []).append(issue)
    return grouped


def _normalize_preview_path_field(
    args: Dict[str, Any],
    field: str,
    keys: Tuple[str, ...],
    allowed_roots: List[Path],
    errors: List[Dict[str, Any]],
    path_errors_by_field: Dict[str, List[Dict[str, Any]]],
    *,
    required: bool = False,
    must_exist: bool = False,
    must_be_file: bool = False,
    must_be_dir: bool = False,
) -> str:
    existing_errors = path_errors_by_field.get(field) or []
    if existing_errors:
        errors.extend(existing_errors)
        return ""
    return _normalize_portal_path_arg(
        _pick(args, *keys, default=""),
        field,
        allowed_roots,
        errors,
        required=required,
        must_exist=must_exist,
        must_be_file=must_be_file,
        must_be_dir=must_be_dir,
    )


def _lux_config_metadata() -> Dict[str, Any]:
    cpu_cap = _portal_soft_cpu_worker_cap()
    gpu_cap = _portal_soft_gpu_worker_cap()
    return {
        "pipeline": "lux-depth-v3",
        "advanced_sections": ["advanced", "governance", "reconstruction"],
        "estimate_bands": {
            "runtime": ["low", "medium", "high"],
            "gpu_pressure": ["low", "medium", "high"],
            "research_risk": ["none", "research_only", "experimental"],
        },
        "backend_catalog": {
            "da3": {
                "label": "DA3",
                "kind": "depth_backend",
                "operator_summary": (
                    "Default managed depth backend for standard Lux runs. The portal default uses "
                    "the Apache-2.0 DA3 metric model unless a research model is selected explicitly."
                ),
                "policy_posture": {
                    "code": "governed_default",
                    "label": "Governed default",
                    "detail": (
                        "Treat the selected DA3 model key and backend-owned release policy as the operator source of truth."
                    ),
                },
                "required_acknowledgments": [],
                "checkpoint_expectation": {
                    "required": False,
                    "field": None,
                    "detail": (
                        "Prefers the repo-local canary runtime when it is"
                        " available, but base readiness is evaluated"
                        " separately."
                    ),
                },
                "model_provider_label": "Depth Anything",
                "model_display_label": "Depth Anything v3",
                "default_model_key": PORTAL_DEFAULT_DA3_MODEL_KEY,
                "model_selector_field": "model_key",
            },
            "depth_pro": {
                "label": "Depth Pro",
                "kind": "depth_backend",
                "operator_summary": (
                    "Metric depth backend reserved for research-oriented runs" " and higher-cost validation."
                ),
                "policy_posture": {
                    "code": "research_only",
                    "label": "Research only",
                    "detail": (
                        "This backend stays behind explicit" " non-commercial and Apple research-license" " acknowledgments."
                    ),
                },
                "required_acknowledgments": [
                    {
                        "field": "non_commercial_ok",
                        "label": "Non-commercial acknowledgment",
                    },
                    {
                        "field": "accept_apple_depth_pro_research_license",
                        "label": "Apple Depth Pro research license",
                    },
                ],
                "checkpoint_expectation": {
                    "required": True,
                    "field": None,
                    "detail": ("Requires a local Depth Pro checkpoint in the active" " runtime before execution."),
                },
                "model_provider_label": "Apple",
                "model_display_label": "Depth Pro",
            },
            "efficientsam": {
                "label": "EfficientSAM",
                "kind": "segmentation_backend",
                "operator_summary": (
                    "Lighter segmentation backend for managed runs that need" " masks without the heaviest research posture."
                ),
                "policy_posture": {
                    "code": "managed_optional",
                    "label": "Managed optional",
                    "detail": (
                        "Suitable for standard segmentation coverage when the" " run contract does not require the SAM2 path."
                    ),
                },
                "required_acknowledgments": [],
                "checkpoint_expectation": {
                    "required": False,
                    "field": None,
                    "detail": "No explicit checkpoint path is required.",
                },
                "model_provider_label": "EfficientSAM",
                "model_display_label": "EfficientSAM",
            },
            "sam2": {
                "label": "SAM2",
                "kind": "segmentation_backend",
                "operator_summary": ("Highest-fidelity segmentation path for runs that need" " stronger scene coverage."),
                "policy_posture": {
                    "code": "experimental_segmentation",
                    "label": "Experimental",
                    "detail": (
                        "Use when the run benefits from deeper segmentation"
                        " coverage and the higher runtime cost is acceptable."
                    ),
                },
                "required_acknowledgments": [],
                "checkpoint_expectation": {
                    "required": False,
                    "field": "sam2_checkpoint_path",
                    "detail": (
                        "A local checkpoint path is optional. Managed flows only"
                        " accept repo-controlled SAM2 paths or files whose"
                        " checksum matches the governed SAM2 manifest."
                    ),
                },
                "model_provider_label": "Meta",
                "model_display_label": "SAM2 Hiera",
            },
            "stub": {
                "label": "Stub",
                "kind": "segmentation_backend",
                "operator_summary": ("Deterministic no-model fallback used for contract checks" " and low-risk iteration."),
                "policy_posture": {
                    "code": "deterministic_fallback",
                    "label": "Deterministic fallback",
                    "detail": ("Keeps segmentation semantics explicit without adding" " a model dependency."),
                },
                "required_acknowledgments": [],
                "checkpoint_expectation": {
                    "required": False,
                    "field": None,
                    "detail": "No checkpoint is used.",
                },
                "model_provider_label": "Built-in",
                "model_display_label": "Portal stub",
            },
        },
        "model_catalog": {
            "da3": _lux_da3_model_options(),
        },
        "debug_bundle_policy": {
            "acknowledgement_required": True,
            "destination_template": LUX_DEBUG_BUNDLE_DESTINATION_TEMPLATE,
            "includes": [
                "scene_manifest",
                "camera_payload",
                "input_image_copies",
                "segmentation_overlays",
                "reprojection_preview",
            ],
            "sensitivity": "camera_metadata_and_source_images",
        },
        "fields": {
            "model_key": {
                "label": "DA3 Model",
                "kind": "enum",
                "default": PORTAL_DEFAULT_DA3_MODEL_KEY,
                "helper_text": (
                    "Selects the DA3 registry model. DA3 Metric is Apache-2.0; DA3 Research requires "
                    "a non-commercial acknowledgment."
                ),
                "options": _lux_da3_model_options(),
            },
            "reconstruction_tier": {
                "label": "Reconstruction Tier",
                "kind": "enum",
                "default": "apex_research",
                "helper_text": "Selects the research reconstruction posture for the next run.",
                "options": [
                    {
                        "value": "apex_research",
                        "label": "APEX Research",
                        "description": "Balanced research reconstruction with moderate runtime.",
                        "runtime_band": "medium",
                        "research_risk": "research_only",
                    },
                    {
                        "value": "apex_research_ultra",
                        "label": "APEX Research Ultra",
                        "description": "Higher-cost research tier with heavier runtime pressure.",
                        "runtime_band": "high",
                        "research_risk": "research_only",
                    },
                    {
                        "value": "experimental",
                        "label": "Experimental",
                        "description": "Highest-risk research tier reserved for experimentation.",
                        "runtime_band": "high",
                        "research_risk": "experimental",
                    },
                ],
            },
            "reconstruction_iterations": {
                "label": "Reconstruction Iterations",
                "kind": "integer",
                "default": 1000,
                "min": 1,
                "recommended": {"fast": 250, "balanced": 1000, "high_quality": 2000},
                "warning_threshold": 2000,
                "helper_text": "Higher iterations improve optimization quality but increase runtime.",
            },
            "grouping_mode": {
                "label": "Grouping Mode",
                "kind": "enum",
                "default": "single",
                "options": [
                    {
                        "value": "single",
                        "label": "Single",
                        "description": "Treat the full input set as one scene.",
                    },
                    {
                        "value": "parent_dir",
                        "label": "Parent Directory",
                        "description": "Group images by parent directory for multi-view scenes.",
                    },
                ],
            },
            "raw_ingest_mode": {
                "label": "RAW Ingest Mode",
                "kind": "enum",
                "default": "auto",
                "options": [
                    {"value": "auto", "label": "Auto"},
                    {"value": "force_rawpy", "label": "Force rawpy"},
                    {"value": "force_preview", "label": "Force preview"},
                ],
                "helper_text": "Controls how RAW files are decoded before downstream stages.",
            },
            "raw_wb_mode": {
                "label": "RAW WB Mode",
                "kind": "locked",
                "default": "camera",
                "display_value": "camera",
                "helper_text": "The backend currently supports only camera white balance.",
            },
            "raw_demosaic": {
                "label": "RAW Demosaic",
                "kind": "locked",
                "default": "AHD",
                "display_value": "AHD",
                "helper_text": "The backend currently supports only AHD demosaic.",
            },
            "max_workers": {
                "label": "Max Workers",
                "kind": "optional_integer",
                "min": 1,
                "soft_max": cpu_cap,
                "default_mode": "auto",
                "helper_text": "Auto lets the runtime choose a safe CPU worker cap for the current environment.",
            },
            "max_gpu_workers": {
                "label": "Max GPU Workers",
                "kind": "optional_integer",
                "min": 1,
                "soft_max": gpu_cap,
                "default_mode": "auto",
                "helper_text": "Auto keeps GPU parallelism conservative to reduce VRAM contention.",
            },
            "log_level": {
                "label": "Log Level",
                "kind": "enum",
                "default": "",
                "options": [
                    {"value": "", "label": "Default"},
                    {"value": "DEBUG", "label": "DEBUG"},
                    {"value": "INFO", "label": "INFO"},
                    {"value": "WARNING", "label": "WARNING"},
                    {"value": "ERROR", "label": "ERROR"},
                ],
            },
            "vlm_captioning_model": {
                "label": "FastVLM Model",
                "kind": "enum_or_path",
                "default": "default",
                "options": [
                    {"value": "default", "label": "Default"},
                    {"value": "review", "label": "Review"},
                    {"value": "smoke", "label": "Smoke"},
                ],
                "helper_text": "Advisory caption model role or repo-safe checkpoint path.",
            },
            "vlm_captioning_proxy_format": {
                "label": "FastVLM Proxy Format",
                "kind": "enum",
                "default": "png",
                "options": [
                    {"value": "png", "label": "PNG"},
                    {"value": "jpeg", "label": "JPEG"},
                ],
                "helper_text": "Image proxy format for the isolated FastVLM subprocess.",
            },
            "vlm_captioning_max_side_px": {
                "label": "FastVLM Proxy Max Side",
                "kind": "integer",
                "default": 1600,
                "min": 1,
                "helper_text": "Largest proxy side length in pixels.",
            },
            "fastvlm_timeout_seconds": {
                "label": "FastVLM Timeout",
                "kind": "integer",
                "default": 180,
                "min": 1,
                "helper_text": "Subprocess timeout for advisory captioning.",
            },
        },
    }


def _lux_estimate_summary(normalized_args: Dict[str, Any]) -> Dict[str, Any]:
    runtime_score = 0
    gpu_score = 0
    research_risk = "none"
    reasons: List[str] = []

    if str(normalized_args.get("quality_tier") or "") == "apex":
        runtime_score += 1
    if str(normalized_args.get("depth_backend") or "") == "depth_pro":
        runtime_score += 1
        gpu_score += 1
        research_risk = "research_only"
        reasons.append("depth_pro_research_backend")
    if str(normalized_args.get("depth_backend") or "") == "da3":
        spec = _da3_model_spec_for_portal_key(str(normalized_args.get("model_key") or PORTAL_DEFAULT_DA3_MODEL_KEY))
        if spec is not None and bool(getattr(spec, "requires_non_commercial_ok", False)):
            research_risk = "research_only"
            reasons.append("da3_research_model")
    if str(normalized_args.get("segmentation_backend") or "") == "sam2" and _as_bool(
        normalized_args.get("enable_segmentation"),
        False,
    ):
        runtime_score += 1
        gpu_score += 1
        reasons.append("sam2_segmentation")

    if _as_bool(normalized_args.get("enable_reconstruction"), False):
        runtime_score += 1
        gpu_score += 1
        research_risk = "research_only"
        reasons.append("scene_reconstruction")
        iterations = int(normalized_args.get("reconstruction_iterations") or 1000)
        if iterations >= 2000:
            runtime_score += 1
            reasons.append("high_iteration_count")
        if iterations >= 3000:
            gpu_score += 1
        tier = str(normalized_args.get("reconstruction_tier") or "apex_research")
        if tier == "apex_research_ultra":
            runtime_score += 1
            gpu_score += 1
            reasons.append("ultra_reconstruction_tier")
        elif tier == "experimental":
            runtime_score += 1
            gpu_score += 1
            research_risk = "experimental"
            reasons.append("experimental_reconstruction_tier")

    if str(normalized_args.get("raw_ingest_mode") or "") == "force_rawpy":
        runtime_score += 1
        reasons.append("forced_rawpy_ingest")
    if _as_bool(normalized_args.get("emit_scene_debug_bundle"), False):
        runtime_score += 1
        reasons.append("debug_bundle_emission")
    if _as_bool(normalized_args.get("vlm_captioning_enabled"), False):
        runtime_score += 1
        reasons.append("fastvlm_captioning")

    max_gpu_workers = normalized_args.get("max_gpu_workers")
    if isinstance(max_gpu_workers, int) and max_gpu_workers >= 2:
        gpu_score += 1
        reasons.append("gpu_worker_override")
    max_workers = normalized_args.get("max_workers")
    if isinstance(max_workers, int) and max_workers > _portal_soft_cpu_worker_cap():
        runtime_score += 1
        reasons.append("cpu_worker_override")

    runtime_band = _portal_estimate_band(runtime_score)
    gpu_band = _portal_estimate_band(gpu_score)
    if research_risk == "none" and str(normalized_args.get("preset") or "").lower().find("research") >= 0:
        research_risk = "research_only"

    return {
        "runtime_band": runtime_band,
        "gpu_pressure": gpu_band,
        "research_risk": research_risk,
        "reasons": reasons,
        "summary_label": (
            f"{runtime_band.title()} runtime"
            f" · {gpu_band.title()} GPU pressure"
            f" · {research_risk.replace('_', ' ').title()} posture"
        ),
    }


def _lux_debug_bundle_summary(normalized_args: Dict[str, Any]) -> Dict[str, Any]:
    output_dir = str(normalized_args.get("output_dir") or "").strip()
    enabled = _as_bool(normalized_args.get("emit_scene_debug_bundle"), False)
    return {
        "enabled": enabled,
        "requires_acknowledgement": enabled,
        "output_root": output_dir,
        "destination": LUX_DEBUG_BUNDLE_DESTINATION_TEMPLATE,
        "includes": [
            "scene_manifest",
            "camera_payload",
            "input_image_copies",
            "segmentation_overlays",
            "reprojection_preview",
        ],
        "sensitivity": "camera_metadata_and_source_images",
        "notes": [
            "Debug bundles may copy source imagery and camera metadata into the output tree.",
            "Portal dispatch requires an explicit acknowledgement before enabling debug bundle emission.",
        ],
    }


def _resolve_fastvlm_model_selector_path(selector: str) -> Path:
    normalized = str(selector or "default").strip()
    role = normalized.lower()
    if role == "review":
        env_path = os.getenv("TP_FASTVLM_REVIEW_MODEL", "").strip()
    elif role == "default":
        env_path = os.getenv("TP_FASTVLM_MODEL", "").strip()
    else:
        env_path = ""
    if env_path:
        return resolve_fastvlm_model_path(env_path, allowed_roots=tuple(FASTVLM_RUNTIME_ALLOWED_ROOTS))
    return resolve_fastvlm_model_path(normalized, allowed_roots=tuple(FASTVLM_RUNTIME_ALLOWED_ROOTS))


def _portal_existing_path_status(path_text: str, allowed_roots: List[Path], *, expected_type: str) -> Dict[str, Any]:
    text = str(path_text or "").strip()
    status = {
        "path": text,
        "configured": bool(text),
        "exists": False,
        "expected_type": expected_type,
        "status": "missing",
    }
    if not text:
        return status
    try:
        resolved_path = _resolve_allowed_request_path(text, allowed_roots)
    except (OSError, RuntimeError, ValueError, _PortalValidationReasonError):
        status["status"] = "invalid_path"
        return status
    trusted_entry = _trusted_allowed_entry(resolved_path, allowed_roots)
    if trusted_entry is None:
        return status
    try:
        if expected_type == "file":
            exists = trusted_entry.is_file()
        elif expected_type == "dir":
            exists = trusted_entry.is_dir()
        else:
            exists = trusted_entry.exists()
    except OSError:
        exists = False
    status["exists"] = bool(exists)
    status["path"] = _normalize_repo_relative_display_path(text, trusted_entry)
    status["status"] = "ready" if exists else "missing"
    return status


def _normalize_fastvlm_runtime_path_arg(
    value: Any,
    field: str,
    allowed_roots: List[Path],
    errors: List[Dict[str, Any]],
) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        resolved_path = _resolve_allowed_request_path(text, allowed_roots)
    except ValueError as exc:
        reason = _portal_reason_from_exception(exc, default="invalid_path_value")
        errors.append(
            _portal_issue(
                field,
                reason,
                f"{field} must stay within the allowed workspace roots.",
                suggestion=f"Choose a {field} path under the configured repository or temp roots.",
            )
        )
        return ""
    return _normalize_repo_relative_display_path(text, resolved_path)


def _portal_fastvlm_runtime_path_status(path_text: str, allowed_roots: List[Path], *, expected_type: str) -> Dict[str, Any]:
    text = str(path_text or "").strip()
    status = {
        "path": text,
        "configured": bool(text),
        "exists": False,
        "expected_type": expected_type,
        "status": "missing",
    }
    if not text:
        return status
    try:
        resolved_path = _resolve_allowed_request_path(text, allowed_roots)
    except (OSError, RuntimeError, ValueError, _PortalValidationReasonError):
        status["status"] = "invalid_path"
        return status
    trusted_entry = _trusted_allowed_entry(resolved_path, allowed_roots)
    if trusted_entry is None:
        status["path"] = _normalize_repo_relative_display_path(text, resolved_path)
        return status
    try:
        if expected_type == "file":
            exists = trusted_entry.is_file()
        elif expected_type == "dir":
            exists = trusted_entry.is_dir()
        else:
            exists = trusted_entry.exists()
    except OSError:
        exists = False
    status["exists"] = bool(exists)
    status["path"] = _normalize_repo_relative_display_path(text, trusted_entry)
    status["status"] = "ready" if exists else "missing"
    return status


def _portal_default_fastvlm_python_status(default_python_path: Path) -> Dict[str, Any]:
    """Return readiness for the managed default FastVLM venv Python path.

    Python venv executables are commonly symlinks to the system interpreter.
    Keep explicit user-provided paths on the strict realpath-contained path,
    but let the managed default venv path report ready when the symlink itself
    is present under `.runtime/fastvlm`.
    """
    status = {
        "path": str(default_python_path),
        "configured": True,
        "exists": False,
        "expected_type": "file",
        "status": "missing",
    }
    runtime_root = Path(os.path.realpath(default_fastvlm_runtime_root()))
    lexical_path = default_python_path.expanduser()
    if not lexical_path.is_absolute():
        lexical_path = REPO_ROOT / lexical_path
    try:
        lexical_path.relative_to(runtime_root)
    except ValueError:
        status["status"] = "invalid_path"
        return status
    exists = lexical_path.is_file()
    status["exists"] = bool(exists)
    status["path"] = _normalize_repo_relative_display_path(str(default_python_path), lexical_path)
    status["status"] = "ready" if exists else "missing"
    return status


def _fastvlm_runtime_remediation(check_name: str, status: str) -> str:
    if status == "ready":
        return "Ready for advisory FastVLM captioning."
    if status == "invalid_path":
        return "Choose a repo-safe path under the configured FastVLM runtime roots."
    if check_name == "python_executable":
        return "Run make install-fastvlm-runtime or provide the isolated FastVLM Python path."
    if check_name == "mlx_vlm_dir":
        return "Run make install-fastvlm-runtime or provide the pinned mlx-vlm checkout path."
    if check_name == "model_path":
        return "Install the selected FastVLM model role or choose an installed checkpoint path."
    return "Install or configure the optional FastVLM runtime."


def _fastvlm_readiness_check(
    check_name: str,
    path_status: Mapping[str, Any],
    *,
    required: bool,
    invalid_path: str = "",
) -> Dict[str, Any]:
    raw_status = str(path_status.get("status") or "missing").strip().lower()
    status = raw_status if raw_status in {"ready", "missing", "invalid_path"} else "missing"
    path = str(path_status.get("path") or "")
    if invalid_path:
        status = "invalid_path"
        path = invalid_path
    return {
        "status": status,
        "path": path,
        "expected_type": str(path_status.get("expected_type") or ""),
        "required": bool(required),
        "remediation": _fastvlm_runtime_remediation(check_name, status),
    }


def _fastvlm_runtime_readiness(
    *,
    enabled: bool,
    python_status: Mapping[str, Any],
    mlx_status: Mapping[str, Any],
    model_status: Mapping[str, Any],
    invalid_paths: Mapping[str, str],
) -> Dict[str, Any]:
    checks = {
        "python_executable": _fastvlm_readiness_check(
            "python_executable",
            python_status,
            required=enabled,
            invalid_path=str(invalid_paths.get("fastvlm_python_executable") or ""),
        ),
        "mlx_vlm_dir": _fastvlm_readiness_check(
            "mlx_vlm_dir",
            mlx_status,
            required=enabled,
            invalid_path=str(invalid_paths.get("fastvlm_mlx_vlm_dir") or ""),
        ),
        "model_path": _fastvlm_readiness_check(
            "model_path",
            model_status,
            required=enabled,
            invalid_path=str(invalid_paths.get("vlm_captioning_model") or ""),
        ),
    }
    if not enabled:
        status = "off"
    elif any(check["status"] == "invalid_path" for check in checks.values()):
        status = "invalid_config"
    elif all(check["status"] == "ready" for check in checks.values()):
        status = "ready"
    else:
        status = "missing_runtime"
    return {
        "status": status,
        "checks": checks,
        "verification_scope": "path-existence",
    }


def _normalize_vlm_captioning_model(
    raw_model: Any,
    errors: List[Dict[str, Any]],
) -> str:
    model = str(raw_model or "default").strip() or "default"
    role = model.lower()
    if role in ALLOWED_VLM_CAPTIONING_MODEL_ROLES:
        return role

    path_like = model.startswith(".") or "/" in model or "\\" in model or Path(model).is_absolute()
    if not path_like:
        errors.append(
            _portal_issue(
                "vlm_captioning_model",
                "invalid_vlm_captioning_model",
                "FastVLM model must be one of default, review, smoke, or a repo-safe model path.",
                suggestion="Choose a model role or a checkpoint path under the configured workspace roots.",
            )
        )
        return "default"

    normalized_model = _normalize_portal_path_arg(
        model,
        "vlm_captioning_model",
        FASTVLM_RUNTIME_ALLOWED_ROOTS,
        errors,
        required=False,
        must_exist=False,
    )
    return normalized_model or "default"


def _captioning_summary(
    normalized_args: Dict[str, Any],
    *,
    feature_enabled: bool,
    invalid_paths: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    enabled = _as_bool(normalized_args.get("vlm_captioning_enabled"), False)
    invalid_path_values = invalid_paths or {}
    default_python_path = default_fastvlm_runtime_root() / ".venv-fastvlm" / "bin" / "python"
    default_mlx_vlm_dir = default_fastvlm_runtime_root() / "mlx-vlm"
    explicit_python_path = str(normalized_args.get("fastvlm_python_executable") or "")
    python_status = _portal_fastvlm_runtime_path_status(
        str(explicit_python_path or default_python_path),
        FASTVLM_RUNTIME_ALLOWED_ROOTS,
        expected_type="file",
    )
    if not explicit_python_path and python_status.get("status") == "invalid_path":
        python_status = _portal_default_fastvlm_python_status(default_python_path)
    mlx_status = _portal_fastvlm_runtime_path_status(
        str(normalized_args.get("fastvlm_mlx_vlm_dir") or default_mlx_vlm_dir),
        FASTVLM_RUNTIME_ALLOWED_ROOTS,
        expected_type="dir",
    )
    try:
        model_path = _resolve_fastvlm_model_selector_path(str(normalized_args.get("vlm_captioning_model") or "default"))
    except ValueError:
        model_status = {
            "path": str(normalized_args.get("vlm_captioning_model") or "default"),
            "configured": True,
            "exists": False,
            "expected_type": "dir",
            "status": "invalid_path",
        }
    else:
        model_status = _portal_existing_path_status(
            str(model_path),
            FASTVLM_RUNTIME_ALLOWED_ROOTS,
            expected_type="dir",
        )
    runtime_readiness = _fastvlm_runtime_readiness(
        enabled=enabled,
        python_status=python_status,
        mlx_status=mlx_status,
        model_status=model_status,
        invalid_paths=invalid_path_values,
    )
    if not enabled:
        runtime_status = "off"
    elif runtime_readiness["status"] == "ready":
        runtime_status = "ready"
    else:
        runtime_status = "missing_runtime"
    return {
        "feature_enabled": bool(feature_enabled),
        "enabled": enabled,
        "backend": str(normalized_args.get("vlm_captioning_backend") or "fastvlm"),
        "model": str(normalized_args.get("vlm_captioning_model") or "default"),
        "proxy_format": str(normalized_args.get("vlm_captioning_proxy_format") or "png"),
        "max_side_px": int(normalized_args.get("vlm_captioning_max_side_px") or 1600),
        "fastvlm_python_executable": str(normalized_args.get("fastvlm_python_executable") or ""),
        "fastvlm_mlx_vlm_dir": str(normalized_args.get("fastvlm_mlx_vlm_dir") or ""),
        "timeout_seconds": int(normalized_args.get("fastvlm_timeout_seconds") or 180),
        "runtime_path_status": {
            "python_executable": python_status,
            "mlx_vlm_dir": mlx_status,
            "model_path": model_status,
        },
        "runtime_readiness": runtime_readiness,
        "runtime_status": runtime_status,
        "role": "advisory",
        "used_for_quality_gate": False,
    }


def _build_lux_config_preview(
    args: Dict[str, Any],
    *,
    readiness_snapshot: Optional[Dict[str, Any]] = None,
    portal_actor: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    args, path_warnings, path_errors = _normalize_operator_payload_paths("lux-depth-v3", args)
    args, deprecated_output_warnings, deprecated_output_errors = _adapt_deprecated_lux_output_args(args)
    defaults = _lux_portal_defaults(args)
    errors: List[Dict[str, Any]] = [*deprecated_output_errors]
    warnings: List[Dict[str, Any]] = [*path_warnings, *deprecated_output_warnings]
    inactive_fields: List[Dict[str, Any]] = []
    path_errors_by_field = _preview_path_errors_by_field(path_errors)

    normalized_args: Dict[str, Any] = {}
    preset_raw = str(_pick(args, "preset", default=defaults["preset"]) or defaults["preset"]).strip()
    allowed_preset_names = _allowed_preset_names("lux-depth-v3")
    if allowed_preset_names and preset_raw and preset_raw not in allowed_preset_names:
        errors.append(
            _portal_issue(
                "preset",
                "invalid_preset",
                "The selected preset is not supported.",
                suggestion="Select a preset from the catalog.",
            )
        )
        preset_raw = str(defaults["preset"])
    normalized_args["preset"] = preset_raw or defaults["preset"]
    quality = (
        str(_pick(args, "quality_tier", "qualityTier", default=defaults["quality_tier"]) or defaults["quality_tier"])
        .strip()
        .lower()
    )
    if quality not in ALLOWED_QUALITY:
        errors.append(
            _portal_issue(
                "quality_tier",
                "invalid_quality_tier",
                "Quality tier is not supported.",
                suggestion="Choose standard, premium, or apex.",
            )
        )
        quality = str(defaults["quality_tier"])
    normalized_args["quality_tier"] = quality

    depth_backend = _canonical_depth_backend(_pick(args, "depth_backend", "depthBackend", default=defaults["depth_backend"]))
    if depth_backend not in ALLOWED_BACKENDS:
        errors.append(
            _portal_issue(
                "depth_backend",
                "invalid_depth_backend",
                "Depth backend is not supported.",
                suggestion="Choose da3 or depth_pro.",
            )
        )
        depth_backend = str(defaults["depth_backend"])
    normalized_args["depth_backend"] = depth_backend

    da3_model_key = ""
    da3_model_spec: Optional[Any] = None
    if depth_backend == "da3":
        da3_model_key = _canonical_da3_model_key(_pick(args, "model_key", "modelKey", default=defaults["model_key"]))
        da3_model_spec = _da3_model_spec_for_portal_key(da3_model_key)
        if da3_model_spec is None:
            errors.append(
                _portal_issue(
                    "model_key",
                    "invalid_model_key",
                    "The selected DA3 model is not supported.",
                    suggestion="Choose da3-metric for Apache-2.0 usage or da3-research with a non-commercial acknowledgment.",
                )
            )
            da3_model_key = str(defaults["model_key"])
            da3_model_spec = _da3_model_spec_for_portal_key(da3_model_key)
        normalized_args["model_key"] = da3_model_key

    depth_device = str(
        _pick(args, "depth_device", "depthDevice", default=defaults["depth_device"]) or defaults["depth_device"]
    ).strip()
    if depth_device:
        device_token = depth_device.lower()
        if device_token not in ALLOWED_DEPTH_DEVICES:
            errors.append(
                _portal_issue(
                    "depth_device",
                    "invalid_depth_device",
                    "The selected compute device is not supported.",
                    suggestion="Choose cpu, cuda, or mps.",
                )
            )
            depth_device = str(defaults["depth_device"])
        normalized_args["depth_device"] = depth_device

    normalized_args["input_dir"] = _normalize_preview_path_field(
        args,
        "input_dir",
        ("input_dir", "inputDir"),
        ALLOWED_INPUT_ROOTS,
        errors,
        path_errors_by_field,
        required=True,
    )
    normalized_args["output_dir"] = _normalize_preview_path_field(
        args,
        "output_dir",
        ("output_dir", "outputDir"),
        ALLOWED_OUTPUT_ROOTS,
        errors,
        path_errors_by_field,
        required=True,
    )

    segmentation_enabled = _as_bool(
        _pick(args, "enable_segmentation", "enableSegmentation", default=defaults["enable_segmentation"]),
        default=bool(defaults["enable_segmentation"]),
    )
    normalized_args["enable_segmentation"] = segmentation_enabled

    segmentation_backend = (
        str(
            _pick(args, "segmentation_backend", "segmentationBackend", default=defaults["segmentation_backend"])
            or defaults["segmentation_backend"]
        )
        .strip()
        .lower()
    )
    if segmentation_backend not in ALLOWED_SEGMENTATION_BACKENDS:
        errors.append(
            _portal_issue(
                "segmentation_backend",
                "invalid_segmentation_backend",
                "Segmentation backend is not supported.",
                suggestion="Choose stub, efficientsam, or sam2.",
            )
        )
        segmentation_backend = str(defaults["segmentation_backend"])
    normalized_args["segmentation_backend"] = segmentation_backend

    segmentation_cache = (
        str(
            _pick(
                args,
                "segmentation_cache",
                "segmentationCache",
                default=defaults["segmentation_cache"],
            )
            or defaults["segmentation_cache"]
        )
        .strip()
        .lower()
    )
    if segmentation_cache not in ALLOWED_SEGMENTATION_CACHE_POLICIES:
        errors.append(
            _portal_issue(
                "segmentation_cache",
                "invalid_segmentation_cache",
                "Segmentation cache policy is not supported.",
                suggestion="Choose off or read_write.",
            )
        )
        segmentation_cache = str(defaults["segmentation_cache"])
    normalized_args["segmentation_cache"] = segmentation_cache

    sam2_model_size = (
        str(
            _pick(args, "sam2_model_size", "sam2ModelSize", default=defaults["sam2_model_size"]) or defaults["sam2_model_size"]
        )
        .strip()
        .lower()
    )
    if sam2_model_size not in ALLOWED_SAM2_MODEL_SIZES:
        errors.append(
            _portal_issue(
                "sam2_model_size",
                "invalid_sam2_model_size",
                "SAM2 model size is not supported.",
                suggestion="Choose base or large.",
            )
        )
        sam2_model_size = str(defaults["sam2_model_size"])
    normalized_args["sam2_model_size"] = sam2_model_size
    sam2_checkpoint_path = _normalize_preview_path_field(
        args,
        "sam2_checkpoint_path",
        ("sam2_checkpoint_path", "sam2CheckpointPath"),
        ALLOWED_INPUT_ROOTS,
        errors,
        path_errors_by_field,
        required=False,
        must_exist=False,
    )
    if sam2_checkpoint_path:
        if segmentation_backend == "sam2":
            validation = _resolve_managed_sam2_checkpoint_validation(sam2_checkpoint_path)
            if validation.reason == "untrusted_checkpoint_path":
                errors.append(
                    _portal_issue(
                        "sam2_checkpoint_path",
                        "untrusted_checkpoint_path",
                        "SAM2 checkpoint overrides must use a repo-controlled or checksum-verified file.",
                        suggestion=(
                            "Use ./models/sam2/... or ./checkpoints/... for repo-managed checkpoints, "
                            "or provide a file whose SHA-256 matches the governed SAM2 checkpoint manifest."
                        ),
                    )
                )
            elif validation.reason is not None:
                message = _portal_safe_error_message(
                    validation.reason,
                    field="sam2_checkpoint_path",
                )
                errors.append(
                    _portal_issue(
                        "sam2_checkpoint_path",
                        validation.reason,
                        message,
                        suggestion=("Choose an existing checkpoint file under the configured repository or temp roots."),
                    )
                )
            else:
                normalized_args["sam2_checkpoint_path"] = str(validation.normalized_path or sam2_checkpoint_path)
        else:
            normalized_args["sam2_checkpoint_path"] = sam2_checkpoint_path
    normalized_args["sam2_tiling_enabled"] = _as_bool(
        _pick(args, "sam2_tiling_enabled", "sam2TilingEnabled", default=defaults["sam2_tiling_enabled"]),
        default=bool(defaults["sam2_tiling_enabled"]),
    )
    for field_name in (
        "sam2_tile_size_px",
        "sam2_global_pass_longest_side",
        "sam2_max_concurrency",
        "sam2_points_per_side",
        "sam2_points_per_batch",
    ):
        value = _normalize_optional_positive_int(
            _pick(args, field_name, default=defaults[field_name]),
            field_name,
            errors,
        )
        normalized_args[field_name] = int(defaults[field_name]) if value is None else value
    for field_name in ("sam2_overlap_px", "sam2_crop_n_layers"):
        value = _normalize_optional_non_negative_int(
            _pick(args, field_name, default=defaults[field_name]),
            field_name,
            errors,
        )
        normalized_args[field_name] = int(defaults[field_name]) if value is None else value
    for field_name in ("sam2_pred_iou_thresh", "sam2_stability_score_thresh"):
        probability = _normalize_optional_probability(
            _pick(args, field_name, default=defaults[field_name]),
            field_name,
            errors,
        )
        normalized_args[field_name] = float(defaults[field_name]) if probability is None else probability
    if normalized_args["sam2_overlap_px"] >= normalized_args["sam2_tile_size_px"]:
        errors.append(
            _portal_issue(
                "sam2_overlap_px",
                "invalid_sam2_overlap_px",
                "sam2_overlap_px must be smaller than sam2_tile_size_px.",
            )
        )
    normalized_args["strict_segmentation"] = _as_bool(
        _pick(args, "strict_segmentation", "strictSegmentation", default=defaults["strict_segmentation"]),
        default=bool(defaults["strict_segmentation"]),
    )

    output_bit_depth_raw = _pick(
        args,
        "output_bit_depth",
        "outputBitDepth",
        default=defaults["output_bit_depth"],
    )
    try:
        output_bit_depth = _parse_lux_output_bit_depth(output_bit_depth_raw)
    except ValueError:
        errors.append(
            _portal_issue(
                "output_bit_depth",
                "invalid_output_bit_depth",
                "Output bit depth must be 8 or 16.",
            )
        )
        output_bit_depth = int(defaults["output_bit_depth"])
    normalized_args["output_bit_depth"] = output_bit_depth

    for field_name in (
        "materials_v3",
        "pbr",
        "save_float_depth",
        "cache_depth",
        "enable_v2",
        "emit_run_card",
        "non_commercial_ok",
        "accept_apple_depth_pro_research_license",
        "accept_research_tools_license",
        "force_depth",
        "strict_inputs",
        "verify_images",
        "allow_semantic_fallback",
        "verbose",
        "quiet",
        "overwrite",
    ):
        normalized_args[field_name] = _as_bool(
            _pick(args, field_name, default=defaults[field_name]), default=bool(defaults[field_name])
        )
    normalized_args["run_card_version"] = (
        str(_pick(args, "run_card_version", "runCardVersion", default=defaults["run_card_version"]) or "v1").strip().lower()
        or "v1"
    )
    if normalized_args["run_card_version"] not in ALLOWED_RUN_CARD_VERSIONS:
        errors.append(
            _portal_issue(
                "run_card_version",
                "invalid_run_card_version",
                "Run card version must be v1 or v2.",
            )
        )
        normalized_args["run_card_version"] = str(defaults["run_card_version"])
    normalized_args["run_card_include_proofs"] = _as_bool(
        _pick(
            args,
            "run_card_include_proofs",
            "runCardIncludeProofs",
            default=defaults["run_card_include_proofs"],
        ),
        default=bool(defaults["run_card_include_proofs"]),
    )

    normalized_args["v2_preset"] = str(
        _pick(args, "v2_preset", "v2Preset", default=defaults["v2_preset"]) or defaults["v2_preset"]
    ).strip() or str(defaults["v2_preset"])
    v2_input_color = _pick(args, "v2_input_color", "v2InputColor", default="auto")
    if not isinstance(v2_input_color, str) or v2_input_color not in {"auto", "auto_assume_srgb", "srgb", "linear_srgb"}:
        errors.append(
            _portal_issue(
                "v2_input_color", "invalid_input_color", "V2 input color must be auto, auto_assume_srgb, srgb, or linear_srgb."
            )
        )
        v2_input_color = "auto"
    normalized_args["v2_input_color"] = v2_input_color
    normalized_args["enable_reconstruction"] = _as_bool(
        _pick(args, "enable_reconstruction", "enableReconstruction", default=defaults["enable_reconstruction"]),
        default=bool(defaults["enable_reconstruction"]),
    )
    grouping_mode = (
        str(_pick(args, "grouping_mode", "groupingMode", default=defaults["grouping_mode"]) or defaults["grouping_mode"])
        .strip()
        .lower()
    )
    if grouping_mode not in ALLOWED_GROUPING_MODES:
        errors.append(
            _portal_issue(
                "grouping_mode",
                "invalid_grouping_mode",
                "Grouping mode is not supported.",
                suggestion="Choose single or parent_dir.",
            )
        )
        grouping_mode = str(defaults["grouping_mode"])
    normalized_args["grouping_mode"] = grouping_mode

    cameras_sidecar_path = _normalize_preview_path_field(
        args,
        "cameras_sidecar_path",
        ("cameras_sidecar_path", "camerasSidecarPath"),
        ALLOWED_INPUT_ROOTS,
        errors,
        path_errors_by_field,
        required=False,
        must_exist=bool(normalized_args["enable_reconstruction"]),
        must_be_file=True,
    )
    if cameras_sidecar_path:
        normalized_args["cameras_sidecar_path"] = cameras_sidecar_path

    reconstruction_iterations = _normalize_optional_positive_int(
        _pick(args, "reconstruction_iterations", "reconstructionIterations", default=defaults["reconstruction_iterations"]),
        "reconstruction_iterations",
        errors,
    )
    if reconstruction_iterations is None:
        reconstruction_iterations = int(defaults["reconstruction_iterations"])
    normalized_args["reconstruction_iterations"] = reconstruction_iterations

    reconstruction_tier = (
        str(
            _pick(args, "reconstruction_tier", "reconstructionTier", default=defaults["reconstruction_tier"])
            or defaults["reconstruction_tier"]
        )
        .strip()
        .lower()
    )
    if reconstruction_tier not in ALLOWED_RECONSTRUCTION_TIERS:
        errors.append(
            _portal_issue(
                "reconstruction_tier",
                "invalid_reconstruction_tier",
                "Reconstruction tier is not supported.",
                suggestion="Choose apex_research, apex_research_ultra, or experimental.",
            )
        )
        reconstruction_tier = str(defaults["reconstruction_tier"])
    normalized_args["reconstruction_tier"] = reconstruction_tier
    normalized_args["emit_scene_debug_bundle"] = _as_bool(
        _pick(args, "emit_scene_debug_bundle", "emitSceneDebugBundle", default=defaults["emit_scene_debug_bundle"]),
        default=bool(defaults["emit_scene_debug_bundle"]),
    )

    raw_ingest_mode = (
        str(
            _pick(args, "raw_ingest_mode", "rawIngestMode", default=defaults["raw_ingest_mode"]) or defaults["raw_ingest_mode"]
        )
        .strip()
        .lower()
    )
    if raw_ingest_mode not in ALLOWED_RAW_INGEST_MODES:
        errors.append(
            _portal_issue(
                "raw_ingest_mode",
                "invalid_raw_ingest_mode",
                "RAW ingest mode is not supported.",
                suggestion="Choose auto, force_rawpy, or force_preview.",
            )
        )
        raw_ingest_mode = str(defaults["raw_ingest_mode"])
    normalized_args["raw_ingest_mode"] = raw_ingest_mode

    raw_wb_mode = (
        str(_pick(args, "raw_wb_mode", "rawWbMode", default=defaults["raw_wb_mode"]) or defaults["raw_wb_mode"])
        .strip()
        .lower()
    )
    if raw_wb_mode not in ALLOWED_RAW_WB_MODES:
        errors.append(
            _portal_issue(
                "raw_wb_mode",
                "invalid_raw_wb_mode",
                "RAW white-balance mode is not supported.",
                suggestion="The current backend supports only camera.",
            )
        )
        raw_wb_mode = str(defaults["raw_wb_mode"])
    normalized_args["raw_wb_mode"] = raw_wb_mode

    raw_demosaic = (
        str(_pick(args, "raw_demosaic", "rawDemosaic", default=defaults["raw_demosaic"]) or defaults["raw_demosaic"])
        .strip()
        .upper()
    )
    if not _is_valid_demosaic_name(raw_demosaic):
        errors.append(
            _portal_issue(
                "raw_demosaic",
                "invalid_raw_demosaic",
                "RAW demosaic mode is not supported.",
                suggestion=(
                    "Provide a rawpy.DemosaicAlgorithm member name (uppercase letters, digits, "
                    "underscores; must start with a letter). The decode step verifies the name "
                    "against the installed LibRaw build and fails closed for unknown values."
                ),
            )
        )
        raw_demosaic = str(defaults["raw_demosaic"])
    normalized_args["raw_demosaic"] = raw_demosaic

    captioning_feature_enabled = _portal_fastvlm_captioning_enabled(portal_actor)
    vlm_captioning_requested = _as_bool(
        _pick(
            args,
            "vlm_captioning_enabled",
            "vlmCaptioningEnabled",
            default=defaults["vlm_captioning_enabled"],
        ),
        default=bool(defaults["vlm_captioning_enabled"]),
    )
    if vlm_captioning_requested and not captioning_feature_enabled:
        errors.append(
            _portal_issue(
                "vlm_captioning_enabled",
                "captioning_feature_disabled",
                "FastVLM captioning is not enabled for this portal cohort.",
                suggestion="Disable FastVLM captioning or enable the portal captioning feature flag for this cohort.",
            )
        )
        vlm_captioning_requested = False
    normalized_args["vlm_captioning_enabled"] = bool(vlm_captioning_requested)

    vlm_captioning_backend = (
        str(
            _pick(
                args,
                "vlm_captioning_backend",
                "vlmCaptioningBackend",
                default=defaults["vlm_captioning_backend"],
            )
            or defaults["vlm_captioning_backend"]
        )
        .strip()
        .lower()
    )
    if vlm_captioning_backend not in ALLOWED_VLM_CAPTIONING_BACKENDS:
        errors.append(
            _portal_issue(
                "vlm_captioning_backend",
                "invalid_vlm_captioning_backend",
                "FastVLM is the only supported advisory captioning backend.",
                suggestion="Choose fastvlm.",
            )
        )
        vlm_captioning_backend = str(defaults["vlm_captioning_backend"])
    normalized_args["vlm_captioning_backend"] = vlm_captioning_backend

    captioning_invalid_paths: Dict[str, str] = {}

    def _captioning_invalid_display_value(value: Any) -> str:
        return str(value or "").replace("\x00", "").strip()

    def _record_captioning_error_path(field: str, raw_value: Any, new_errors: List[Dict[str, Any]]) -> None:
        if any(str(issue.get("field") or "") == field for issue in new_errors):
            captioning_invalid_paths[field] = _captioning_invalid_display_value(raw_value)

    raw_captioning_model = _pick(
        args,
        "vlm_captioning_model",
        "vlmCaptioningModel",
        default=defaults["vlm_captioning_model"],
    )
    before_captioning_model_errors = len(errors)
    normalized_args["vlm_captioning_model"] = _normalize_vlm_captioning_model(raw_captioning_model, errors)
    _record_captioning_error_path(
        "vlm_captioning_model",
        raw_captioning_model,
        errors[before_captioning_model_errors:],
    )

    vlm_captioning_proxy_format = (
        str(
            _pick(
                args,
                "vlm_captioning_proxy_format",
                "vlmCaptioningProxyFormat",
                default=defaults["vlm_captioning_proxy_format"],
            )
            or defaults["vlm_captioning_proxy_format"]
        )
        .strip()
        .lower()
    )
    if vlm_captioning_proxy_format not in ALLOWED_VLM_CAPTIONING_PROXY_FORMATS:
        errors.append(
            _portal_issue(
                "vlm_captioning_proxy_format",
                "invalid_vlm_captioning_proxy_format",
                "FastVLM proxy format must be png or jpeg.",
                suggestion="Choose png or jpeg.",
            )
        )
        vlm_captioning_proxy_format = str(defaults["vlm_captioning_proxy_format"])
    normalized_args["vlm_captioning_proxy_format"] = vlm_captioning_proxy_format

    max_side_px = _normalize_optional_positive_int(
        _pick(
            args,
            "vlm_captioning_max_side_px",
            "vlmCaptioningMaxSidePx",
            default=defaults["vlm_captioning_max_side_px"],
        ),
        "vlm_captioning_max_side_px",
        errors,
    )
    normalized_args["vlm_captioning_max_side_px"] = (
        int(defaults["vlm_captioning_max_side_px"]) if max_side_px is None else max_side_px
    )

    def _captioning_path_value(field: str, aliases: Tuple[str, ...]) -> str:
        existing_errors = path_errors_by_field.get(field) or []
        raw_value = _pick(args, *aliases, default="")
        if existing_errors:
            errors.extend(existing_errors)
            captioning_invalid_paths[field] = _captioning_invalid_display_value(raw_value)
            return ""
        field_supplied = raw_value is not None and bool(str(raw_value).strip())
        if not field_supplied:
            return ""
        before_path_errors = len(errors)
        normalized_path = _normalize_fastvlm_runtime_path_arg(
            raw_value,
            field,
            FASTVLM_RUNTIME_ALLOWED_ROOTS,
            errors,
        )
        _record_captioning_error_path(field, raw_value, errors[before_path_errors:])
        return normalized_path

    normalized_args["fastvlm_python_executable"] = _captioning_path_value(
        "fastvlm_python_executable",
        ("fastvlm_python_executable", "fastvlmPythonExecutable"),
    )
    normalized_args["fastvlm_mlx_vlm_dir"] = _captioning_path_value(
        "fastvlm_mlx_vlm_dir",
        ("fastvlm_mlx_vlm_dir", "fastvlmMlxVlmDir"),
    )
    fastvlm_timeout_seconds = _normalize_optional_positive_int(
        _pick(
            args,
            "fastvlm_timeout_seconds",
            "fastvlmTimeoutSeconds",
            default=defaults["fastvlm_timeout_seconds"],
        ),
        "fastvlm_timeout_seconds",
        errors,
    )
    normalized_args["fastvlm_timeout_seconds"] = (
        int(defaults["fastvlm_timeout_seconds"]) if fastvlm_timeout_seconds is None else fastvlm_timeout_seconds
    )
    captioning_summary = _captioning_summary(
        normalized_args,
        feature_enabled=captioning_feature_enabled,
        invalid_paths=captioning_invalid_paths,
    )
    if normalized_args["vlm_captioning_enabled"]:
        warnings.append(
            _portal_issue(
                "vlm_captioning_enabled",
                "vlm_captioning_advisory_only",
                "FastVLM captions are advisory sidecar metadata and are not used for quality gates.",
                suggestion="Review captions as operator context only.",
            )
        )
        runtime_readiness = captioning_summary.get("runtime_readiness") or {}
        if captioning_summary.get("runtime_status") == "missing_runtime":
            warnings.append(
                _portal_issue(
                    "fastvlm_python_executable",
                    "fastvlm_runtime_missing",
                    "FastVLM runtime paths are not fully present; caption sidecars may be skipped at run time.",
                    suggestion="Install the optional FastVLM runtime under ./.runtime/fastvlm when captions are needed.",
                )
            )
        if isinstance(runtime_readiness, dict):
            readiness_checks = runtime_readiness.get("checks") or {}
            if isinstance(readiness_checks, dict):
                check_fields = {
                    "python_executable": "fastvlm_python_executable",
                    "mlx_vlm_dir": "fastvlm_mlx_vlm_dir",
                    "model_path": "vlm_captioning_model",
                }
                for check_name, check in readiness_checks.items():
                    if not isinstance(check, dict) or check.get("status") != "missing":
                        continue
                    warnings.append(
                        _portal_issue(
                            check_fields.get(str(check_name), "vlm_captioning_model"),
                            f"fastvlm_runtime_{check_name}_missing",
                            f"FastVLM {check_name.replace('_', ' ')} is not ready for advisory captioning.",
                            suggestion=str(check.get("remediation") or "Install or configure the optional FastVLM runtime."),
                        )
                    )

    max_workers = _normalize_optional_positive_int(_pick(args, "max_workers", "maxWorkers"), "max_workers", errors)
    max_gpu_workers = _normalize_optional_positive_int(
        _pick(args, "max_gpu_workers", "maxGpuWorkers"), "max_gpu_workers", errors
    )
    if max_workers is not None:
        normalized_args["max_workers"] = max_workers
    if max_gpu_workers is not None:
        normalized_args["max_gpu_workers"] = max_gpu_workers

    log_level = str(_pick(args, "log_level", "logLevel", default="") or "").strip().upper()
    if log_level and log_level not in ALLOWED_LOG_LEVELS:
        errors.append(
            _portal_issue(
                "log_level",
                "invalid_log_level",
                "Log level is not supported.",
                suggestion="Choose DEBUG, INFO, WARNING, or ERROR.",
            )
        )
        log_level = ""
    if log_level:
        normalized_args["log_level"] = log_level

    if normalized_args["verbose"] and normalized_args["quiet"]:
        errors.append(
            _portal_issue(
                "verbose",
                "conflicting_log_verbosity_flags",
                "verbose and quiet cannot both be enabled.",
                suggestion="Disable either verbose or quiet before dispatch.",
            )
        )

    if depth_backend == "depth_pro":
        if not normalized_args["non_commercial_ok"]:
            errors.append(
                _portal_issue(
                    "non_commercial_ok",
                    "depth_pro_non_commercial_required",
                    "Depth Pro requires a non-commercial acknowledgment before dispatch.",
                    suggestion="Acknowledge non-commercial use to continue with Depth Pro.",
                )
            )
        if not normalized_args["accept_apple_depth_pro_research_license"]:
            errors.append(
                _portal_issue(
                    "accept_apple_depth_pro_research_license",
                    "depth_pro_license_required",
                    "Depth Pro requires the Apple research license acknowledgment before dispatch.",
                    suggestion="Acknowledge the Apple Depth Pro research license to continue.",
                )
            )

    if (
        depth_backend == "da3"
        and da3_model_spec is not None
        and bool(getattr(da3_model_spec, "requires_non_commercial_ok", False))
        and not normalized_args["non_commercial_ok"]
    ):
        errors.append(
            _portal_issue(
                "non_commercial_ok",
                "da3_model_non_commercial_required",
                "The selected DA3 research model requires a non-commercial acknowledgment.",
                suggestion="Acknowledge non-commercial use or switch the DA3 model to da3-metric.",
            )
        )

    if "v3.1" in str(normalized_args["preset"]).lower() and not normalized_args["non_commercial_ok"]:
        errors.append(
            _portal_issue(
                "non_commercial_ok",
                "research_preset_non_commercial_required",
                "The selected research preset requires a non-commercial acknowledgment.",
                suggestion="Acknowledge non-commercial use or switch to a non-research preset.",
            )
        )

    if quality == "apex" and normalized_args["materials_v3"]:
        if not segmentation_enabled:
            errors.append(
                _portal_issue(
                    "enable_segmentation",
                    "apex_materials_requires_segmentation",
                    "APEX with Materials V3 requires segmentation to be enabled.",
                    suggestion="Enable segmentation or disable Materials V3.",
                )
            )
        if segmentation_backend == "stub":
            errors.append(
                _portal_issue(
                    "segmentation_backend",
                    "apex_materials_requires_real_segmentation",
                    "APEX with Materials V3 cannot use the stub segmentation backend.",
                    suggestion="Choose efficientsam or sam2.",
                )
            )
        if not normalized_args["strict_segmentation"]:
            errors.append(
                _portal_issue(
                    "strict_segmentation",
                    "apex_materials_requires_strict_segmentation",
                    "APEX with Materials V3 requires strict segmentation.",
                    suggestion="Enable strict segmentation or disable Materials V3.",
                )
            )

    if normalized_args["enable_reconstruction"]:
        cameras_sidecar_has_error = any(str(item.get("field") or "").strip() == "cameras_sidecar_path" for item in errors)
        if not normalized_args["non_commercial_ok"]:
            errors.append(
                _portal_issue(
                    "non_commercial_ok",
                    "reconstruction_non_commercial_required",
                    "Scene reconstruction requires a non-commercial acknowledgment.",
                    suggestion="Acknowledge non-commercial use before dispatch.",
                )
            )
        if not normalized_args["accept_research_tools_license"]:
            errors.append(
                _portal_issue(
                    "accept_research_tools_license",
                    "reconstruction_license_required",
                    "Scene reconstruction requires the research-tools license acknowledgment.",
                    suggestion="Acknowledge the research-tools license before dispatch.",
                )
            )
        if "cameras_sidecar_path" not in normalized_args and not cameras_sidecar_has_error:
            warnings.append(
                _portal_issue(
                    "cameras_sidecar_path",
                    "camera_sidecar_missing",
                    "Camera sidecar path is missing; reconstruction may fail for multi-view scenes.",
                    suggestion="Provide a camera sidecar file when available.",
                )
            )
        if grouping_mode == "single":
            warnings.append(
                _portal_issue(
                    "grouping_mode",
                    "reconstruction_single_grouping",
                    'Reconstruction is enabled with grouping mode "single"; overlap may be weak.',
                    suggestion="Use parent_dir for typical multi-view scene folders.",
                )
            )
    else:
        for field_name in LUX_RECONSTRUCTION_INACTIVE_FIELDS:
            value = normalized_args.get(field_name)
            inactive_field = _portal_inactive_reconstruction_field_value(
                args,
                defaults,
                field_name,
                value,
            )
            if inactive_field is not None:
                inactive_fields.append(inactive_field)

    if raw_ingest_mode == "force_rawpy":
        warnings.append(
            _portal_issue(
                "raw_ingest_mode",
                "force_rawpy_runtime_warning",
                "force_rawpy may increase runtime and memory pressure.",
                suggestion="Use auto unless a RAW decode mismatch requires force_rawpy.",
            )
        )

    if isinstance(max_workers, int) and max_workers > _portal_soft_cpu_worker_cap():
        warnings.append(
            _portal_issue(
                "max_workers",
                "cpu_workers_above_recommended_cap",
                "Max workers is above the recommended Portal cap for typical local runs.",
                suggestion=f"Consider { _portal_soft_cpu_worker_cap() } or Auto unless profiling shows a benefit.",
            )
        )
    if isinstance(max_gpu_workers, int):
        if depth_device not in {"cuda", "mps"}:
            warnings.append(
                _portal_issue(
                    "max_gpu_workers",
                    "gpu_workers_without_gpu_device",
                    "Max GPU workers is set while the selected depth device is not GPU-backed.",
                    suggestion="Use Auto or switch to a GPU-backed depth device.",
                )
            )
        elif max_gpu_workers > _portal_soft_gpu_worker_cap():
            warnings.append(
                _portal_issue(
                    "max_gpu_workers",
                    "gpu_workers_above_recommended_cap",
                    "Max GPU workers is above the recommended Portal cap.",
                    suggestion=f"Consider {_portal_soft_gpu_worker_cap()} or Auto to reduce VRAM contention.",
                )
            )

    if normalized_args["emit_scene_debug_bundle"]:
        warnings.append(
            _portal_issue(
                "emit_scene_debug_bundle",
                "debug_bundle_sensitive_output",
                "Debug bundle emission copies source images and camera metadata into the output tree.",
                suggestion="Review the debug bundle acknowledgment before dispatch.",
            )
        )

    effective_args = dict(normalized_args)
    if not normalized_args["enable_reconstruction"]:
        for field_name in LUX_RECONSTRUCTION_INACTIVE_FIELDS:
            effective_args.pop(field_name, None)

    if readiness_snapshot is None:
        readiness_args = dict(normalized_args)
        readiness_snapshot = _evaluate_pipeline_readiness(
            "lux-depth-v3",
            readiness_args,
            require_dispatch_inputs=True,
        )

    argv_preview = ""
    if not errors:
        argv_preview = _format_argv_preview(
            _argv_from_request(
                {
                    "pipeline": "lux-depth-v3",
                    "args": normalized_args,
                },
                execution_args=normalized_args,
            )
        )

    return {
        "pipeline": "lux-depth-v3",
        "normalized_args": effective_args,
        "execution_args": dict(normalized_args),
        "argv_preview": argv_preview,
        "field_errors": errors,
        "field_warnings": warnings,
        "inactive_fields": inactive_fields,
        "readiness": readiness_snapshot,
        "estimate_summary": _lux_estimate_summary(normalized_args),
        "debug_bundle_summary": _lux_debug_bundle_summary(normalized_args),
        "captioning_summary": captioning_summary,
        "next_best_action": _preview_next_best_action(
            pipeline="lux-depth-v3",
            errors=errors,
            warnings=warnings,
            readiness_snapshot=readiness_snapshot,
        ),
    }


def _archive_report_overlaps_bag(bag_dir: Path, report_json: Path) -> bool:
    """Allow report sidecars while protecting bag directories, payloads and tags."""
    bag = tuple(normalize("NFC", part).casefold() for part in bag_dir.parts)
    report = tuple(normalize("NFC", part).casefold() for part in report_json.parts)
    if bag[: len(report)] == report:
        return True
    if report[: len(bag)] != bag:
        return False
    member = report[len(bag)]
    is_manifest = member.endswith(".txt") and member.startswith(("manifest-", "tagmanifest-"))
    return member in ARCHIVE_BAG_CONTENT_ROOTS or is_manifest


def _build_archive_config_preview(
    pipeline: str,
    args: Dict[str, Any],
    *,
    readiness_snapshot: Optional[Dict[str, Any]] = None,
    archive_index_scan_mode: str = "preview",
) -> Dict[str, Any]:
    args, path_warnings, path_errors = _normalize_operator_payload_paths(pipeline, args)
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = list(path_warnings)
    path_errors_by_field = _preview_path_errors_by_field(path_errors)
    normalized_args = dict(args)
    handled_path_fields: set[str] = set()

    def _set_archive_path_field(
        field: str,
        keys: Tuple[str, ...],
        *,
        required: bool = False,
        must_exist: bool = False,
        must_be_file: bool = False,
        must_be_dir: bool = False,
    ) -> str:
        allowed_roots = _allowed_roots_for_scope(
            next((scope for canonical, _, scope in PATH_FIELD_SPECS if canonical == field), PATH_SCOPE_ANY)
        )
        value = _normalize_preview_path_field(
            args,
            field,
            keys,
            allowed_roots,
            errors,
            path_errors_by_field,
            required=required,
            must_exist=must_exist or must_be_dir,
            must_be_file=must_be_file,
            must_be_dir=must_be_dir,
        )
        handled_path_fields.add(field)
        for key in keys:
            normalized_args.pop(key, None)
        if value or required:
            normalized_args[field] = value
        else:
            normalized_args.pop(field, None)
        return value

    _set_archive_path_field("input_dir", ("input_dir", "inputDir"), required=True)
    _set_archive_path_field("output_dir", ("output_dir", "outputDir"), required=True)

    default_command = ARCHIVE_GATE_DEFAULT_COMMANDS[pipeline]
    archive_command = str(_pick(args, "archive_command", "archiveCommand", default=default_command) or "").strip()
    if not archive_command:
        archive_command = default_command
    normalized_args["archive_command"] = archive_command
    if archive_command and archive_command not in ARCHIVE_GATE_ALLOWED_COMMANDS[pipeline]:
        errors.append(
            _portal_issue(
                "payload",
                "invalid_archive_command",
                _portal_safe_error_message("invalid_archive_command"),
            )
        )
    command = archive_command or default_command

    if command in {"fixity-scan", "fixity-verify", "manifest-build"}:
        _set_archive_path_field(
            "archive_index",
            ("archive_index", "archiveIndex"),
            required=command in {"fixity-scan", "manifest-build"},
            must_exist=command in {"fixity-scan", "manifest-build"},
            must_be_file=command in {"fixity-scan", "manifest-build"},
        )
    if command == "fixity-scan" and any(key in args for key in ("archive_root", "archiveRoot")):
        _set_archive_path_field(
            "archive_root",
            ("archive_root", "archiveRoot"),
            must_exist=True,
            must_be_dir=True,
        )
    if command in {"fixity-verify", "manifest-build"}:
        _set_archive_path_field(
            "hash_manifest",
            ("hash_manifest", "hashManifest"),
            required=True,
            must_exist=True,
            must_be_file=True,
        )
    if command == "rights-apply":
        _set_archive_path_field(
            "policy_yaml",
            ("policy_yaml", "policyYaml"),
            required=True,
            must_exist=True,
            must_be_file=True,
        )
    if command in {"rights-apply", "bag-build", "dedup-plan", "mets-export", "prov-export", "stac-export"}:
        _set_archive_path_field(
            "manifest_jsonl",
            ("manifest_jsonl", "manifestJsonl"),
            required=True,
            must_exist=True,
            must_be_file=True,
        )
    if command == "bag-validate":
        _set_archive_path_field(
            "bag_dir",
            ("bag_dir", "bagDir"),
            required=True,
            must_exist=True,
            must_be_dir=True,
        )
    if command == "bag-build" and _uses_dispatch_authority():
        output_dir = normalized_args["output_dir"]
        output_root = REPO_ROOT / output_dir
        relative_outputs: dict[str, Path] = {}
        for field, alias, default in (
            ("bag_dir", "bagDir", ARCHIVE_BAG_DIR_DEFAULT),
            ("report_json", "reportJson", ARCHIVE_BAG_REPORT_DEFAULT),
        ):
            previous_errors = len(errors)
            path = _set_archive_path_field(field, (field, alias))
            if not output_dir or len(errors) != previous_errors:
                continue
            # Preview paths preserve the operator's relative or absolute spelling.
            target = REPO_ROOT / path if path else output_root / default
            if target.is_relative_to(output_root):
                relative_outputs[field] = target.relative_to(output_root)
            else:
                errors.append(
                    _portal_issue(
                        field,
                        "archive_output_outside_output_dir",
                        "Choose a path inside Output Directory.",
                    )
                )
        if len(relative_outputs) == 2 and _archive_report_overlaps_bag(
            relative_outputs["bag_dir"], relative_outputs["report_json"]
        ):
            errors.append(
                _portal_issue(
                    "report_json",
                    "archive_report_overlaps_bag",
                    "Choose a report file that does not overlap the bag directory, payload, or tag files.",
                )
            )

    for field, keys, _scope in PATH_FIELD_SPECS:
        if field in handled_path_fields:
            continue
        if field in normalized_args:
            continue
        if not any(key in args for key in keys):
            continue
        _set_archive_path_field(field, keys)

    archive_integer_specs: List[Tuple[str, Tuple[str, ...], int, int]] = []
    if command in {"fixity-scan", "fixity-verify"}:
        archive_integer_specs.append(("workers", ("workers",), 1, 1))
    if command == "fixity-verify":
        archive_integer_specs.append(("verify_sample", ("verify_sample", "verifySample"), 0, 0))
    for canonical_field, keys, minimum, default_value in archive_integer_specs:
        value = _pick(args, *keys, default=None)
        if value is None or (isinstance(value, str) and not value.strip()):
            normalized_args[canonical_field] = default_value
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            errors.append(
                _portal_issue(
                    canonical_field,
                    "invalid_archive_integer_option",
                    _portal_safe_error_message("invalid_archive_integer_option"),
                )
            )
            continue
        if parsed < minimum:
            errors.append(
                _portal_issue(
                    canonical_field,
                    "invalid_archive_integer_option",
                    _portal_safe_error_message("invalid_archive_integer_option"),
                )
            )
            continue
        normalized_args[canonical_field] = parsed

    archive_path_error_fields = {str(item.get("field") or "") for item in errors if isinstance(item, Mapping)}
    if (
        command == "fixity-scan"
        and "archive_index" not in archive_path_error_fields
        and "input_dir" not in archive_path_error_fields
        and "archive_root" not in archive_path_error_fields
    ):
        archive_index_text = str(
            _pick(args, "archive_index", "archiveIndex", default=normalized_args.get("archive_index") or "") or ""
        ).strip()
        archive_root_was_explicit = _pick(args, "archive_root", "archiveRoot", default=None) is not None
        archive_root_text = str(
            _pick(
                args,
                "archive_root",
                "archiveRoot",
                default=_pick(args, "input_dir", "inputDir", default=normalized_args.get("input_dir") or ""),
            )
            or ""
        ).strip()
        if archive_index_text and archive_root_text:
            index_preflight = _validate_archive_index_against_root(
                Path(archive_index_text),
                Path(archive_root_text),
                scan_mode=archive_index_scan_mode,
            )
            root_reason = _archive_index_preflight_root_reason(index_preflight)
            if root_reason is not None:
                archive_root_field = "archive_root" if archive_root_was_explicit else "input_dir"
                errors.append(
                    _portal_issue(
                        archive_root_field,
                        "not_a_directory" if root_reason != "archive_root_symlink" else "invalid_path_value",
                        (
                            f"{archive_root_field} must be an existing directory."
                            if root_reason != "archive_root_symlink"
                            else f"{archive_root_field} must be a real directory, not a symlink."
                        ),
                        suggestion=f"Choose an existing directory for {archive_root_field} under the allowed input roots.",
                    )
                )
            elif not index_preflight["ok"]:
                errors.append(
                    _portal_issue(
                        "archive_index",
                        "archive_index_root_mismatch",
                        _archive_index_preflight_message(index_preflight),
                        suggestion="Rebuild the archive index from the selected archive root.",
                    )
                )

    if readiness_snapshot is None:
        readiness_snapshot = _evaluate_pipeline_readiness(
            pipeline,
            normalized_args,
            require_dispatch_inputs=True,
            archive_index_scan_mode=archive_index_scan_mode,
        )

    argv_preview = ""
    if not errors:
        try:
            argv_preview = _format_argv_preview(
                _argv_from_request(
                    {"pipeline": pipeline, "args": normalized_args},
                    execution_args=normalized_args,
                )
            )
        except ValueError as exc:
            reason = _portal_reason_from_exception(exc)
            errors.append(
                _portal_issue(
                    "payload",
                    reason,
                    _portal_safe_error_message(reason),
                )
            )

    return {
        "pipeline": pipeline,
        "normalized_args": normalized_args,
        "execution_args": dict(normalized_args),
        "argv_preview": argv_preview,
        "field_errors": errors,
        "field_warnings": warnings,
        "inactive_fields": [],
        "readiness": readiness_snapshot,
        "estimate_summary": {},
        "debug_bundle_summary": {},
        "next_best_action": _preview_next_best_action(
            pipeline=pipeline,
            errors=errors,
            warnings=warnings,
            readiness_snapshot=readiness_snapshot,
        ),
    }


def _reject_unechoable_preview_args(pipeline: str, args: Dict[str, Any], preview: Dict[str, Any]) -> Dict[str, Any]:
    """Flag args JSON cannot echo (NaN, Infinity, 1e400, unpaired surrogates).

    Valid JSON can carry such values, but the strict response encoder cannot
    serialise them back. Each offending arg becomes a field error (so dispatch
    is refused) and the whole preview is echoed with those values as ``null``.
    """
    issues = _portal_json_payload.unechoable_arg_fields(args)
    if issues:
        errors = list(preview.get("field_errors") or [])
        flagged = {issue.get("field") for issue in errors if isinstance(issue, dict)}
        for field, reason in issues:
            if field in flagged:
                continue
            flagged.add(field)
            errors.append(_portal_issue(field, reason, _portal_safe_error_message(reason, field=field)))
        preview["field_errors"] = errors
        if "argv_preview" in preview:
            preview["argv_preview"] = ""
        preview["next_best_action"] = _preview_next_best_action(
            pipeline=pipeline,
            errors=errors,
            warnings=list(preview.get("field_warnings") or []),
            readiness_snapshot=preview.get("readiness") if isinstance(preview.get("readiness"), dict) else None,
        )
    safe_preview = _portal_json_payload.json_safe_echo(preview)
    return safe_preview if isinstance(safe_preview, dict) else preview


def _build_config_preview(
    payload: Dict[str, Any],
    *,
    readiness_snapshot: Optional[Dict[str, Any]] = None,
    archive_index_scan_mode: str = "preview",
    portal_actor: Optional[Mapping[str, Any]] = None,
    tenant: Optional[TenantContext] = None,
) -> Dict[str, Any]:
    pipeline = str(payload.get("pipeline") or "").strip()
    args = payload.get("args")
    if not isinstance(args, dict):
        args = {}
    if pipeline in MANAGED_PHOTOGRAPHY_PIPELINES:
        if pipeline == "lux-depth":
            from transformation_portal.portal.lux_depth_jobs import lux_depth_config_preview

            preview = lux_depth_config_preview(args, policy=_execution_policy(), tenant=tenant)
        elif pipeline == "lux-depth-v6":
            from transformation_portal.portal.photography_v6_jobs import v6_config_preview

            preview = v6_config_preview(args, policy=_execution_policy(), tenant=tenant)
        else:
            from transformation_portal.portal.photography_jobs import photography_config_preview

            preview = photography_config_preview(args, policy=_execution_policy(), tenant=tenant)
        preview["next_best_action"] = _preview_next_best_action(
            pipeline=pipeline, errors=preview["field_errors"], warnings=[], readiness_snapshot=preview["readiness"]
        )
        return _reject_unechoable_preview_args(pipeline, args, preview)
    if pipeline == "lux-depth-v3":
        preview = _build_lux_config_preview(
            args,
            readiness_snapshot=readiness_snapshot,
            portal_actor=portal_actor,
        )
        return _reject_unechoable_preview_args(pipeline, args, preview)
    if pipeline in ARCHIVE_GATE_PIPELINES:
        preview = _build_archive_config_preview(
            pipeline,
            args,
            readiness_snapshot=readiness_snapshot,
            archive_index_scan_mode=archive_index_scan_mode,
        )
        return _reject_unechoable_preview_args(pipeline, args, preview)
    raise ValueError("Unsupported pipeline")


async def _build_config_preview_threaded(
    payload: Dict[str, Any],
    *,
    readiness_snapshot: Optional[Dict[str, Any]] = None,
    archive_index_scan_mode: str = "preview",
    portal_actor: Optional[Mapping[str, Any]] = None,
    tenant: Optional[TenantContext] = None,
) -> Dict[str, Any]:
    tenant_kwargs: Dict[str, Any] = {"tenant": tenant} if tenant is not None else {}
    return await asyncio.to_thread(
        _build_config_preview,
        payload,
        readiness_snapshot=readiness_snapshot,
        archive_index_scan_mode=archive_index_scan_mode,
        portal_actor=portal_actor,
        **tenant_kwargs,
    )


def _portal_sanitize_metadata(metadata: Any) -> Dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    sanitized: Dict[str, Any] = {}
    for key, value in metadata.items():
        key_text = str(key or "").strip().lower()
        if not _portal_is_token(key_text):
            continue
        if key_text == "pipeline":
            continue
        if isinstance(value, bool):
            sanitized[key_text] = value
            continue
        if isinstance(value, int) and not isinstance(value, bool):
            sanitized[key_text] = value
            continue
        if isinstance(value, float):
            if not math.isfinite(value):
                continue
            sanitized[key_text] = round(value, 4)
            continue
        if isinstance(value, str):
            text = value.strip().lower()
            if _portal_is_token(text):
                sanitized[key_text] = text
    return sanitized


def _verified_frontdoor_actor(request: Optional[Request]) -> Dict[str, str]:
    if request is None:
        raise IdentityAssertionError("request required")
    existing = getattr(request.state, "verified_frontdoor_actor", None)
    if isinstance(existing, dict):
        return dict(existing)
    raw_path = request.scope.get("raw_path", request.url.path.encode("utf-8"))
    query = request.scope.get("query_string", b"")
    try:
        target = raw_path.decode("ascii") + ("?" + query.decode("ascii") if query else "")
    except UnicodeError as exc:
        raise IdentityAssertionError("invalid request target") from exc
    actor = verify_actor_assertion(
        str(request.headers.get(ACTOR_ASSERTION_HEADER) or ""),
        secret=FRONTDOOR_IDENTITY_SECRET,
        method=request.method,
        target=target,
    )
    request.state.verified_frontdoor_actor = actor
    return actor


def _portal_actor_from_request(request: Request) -> Dict[str, str]:
    if PILOT_CONTROL_PLANE_ENABLED:
        try:
            return _verified_frontdoor_actor(request)
        except (IdentityAssertionError, IdentityConfigurationError):
            return {}
    actor: Dict[str, str] = {}
    username = str(request.headers.get("x-tp-actor") or "").strip().lower()
    access_email = str(request.headers.get("x-tp-actor-email") or "").strip().lower()
    role = str(request.headers.get("x-tp-actor-role") or "").strip().lower()
    if username:
        actor["username"] = username
    if access_email:
        actor["accessEmail"] = access_email
    if role:
        actor["role"] = role
    return actor


def _portal_rum_auth_mode(request: Request) -> str:
    return "managed" if _portal_actor_from_request(request) else _auth_mode()


def _portal_request_trace_context(request: Request) -> TraceContext:
    existing = getattr(request.state, "trace_context", None)
    if existing is not None:
        return existing
    header_value = str(request.headers.get("traceparent") or "").strip()
    try:
        trace_context = get_or_create_trace_context(header_value or None)
    except ValueError:
        trace_context = get_or_create_trace_context(None)
    request.state.trace_context = trace_context
    return trace_context


def _record_portal_event(payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    event_type = str(payload.get("event_type") or "").strip().lower()
    if event_type not in PORTAL_ALLOWED_EVENT_TYPES:
        return None, "invalid_event_type"

    pipeline = str(payload.get("pipeline") or "").strip()
    if pipeline and pipeline not in ALLOWED_PIPELINES:
        return None, "invalid_pipeline"

    surface = str(payload.get("surface") or "").strip().lower()
    if surface and surface not in PORTAL_ALLOWED_EVENT_SURFACES:
        return None, "invalid_surface"

    field = str(payload.get("field") or "").strip()
    if field and field not in PORTAL_ALLOWED_EVENT_FIELDS:
        return None, "invalid_field"

    reasons_raw = payload.get("reasons") or []
    reasons: List[str] = []
    if isinstance(reasons_raw, list):
        for item in reasons_raw[:8]:
            token = str(item or "").strip().lower()
            if _portal_is_token(token):
                reasons.append(token)

    record = {
        "schema": "tp.orchestrator.portal_event.v1",
        "timestamp": int(time.time()),
        "event_type": event_type,
        "pipeline": pipeline or "",
        "surface": surface or "",
        "field": field or "",
        "metadata": _portal_sanitize_metadata(payload.get("metadata")),
        "reasons": reasons,
    }
    LOGGER.info("portal_event %s", json.dumps(record, sort_keys=True))
    return record, None


def _persist_portal_event_record(record: Dict[str, Any], log_path: Optional[Path]) -> None:
    if log_path is None:
        return
    encoded_record = (json.dumps(record, sort_keys=True) + "\n").encode("utf-8")
    try:
        log_path = _portal_path_security.validate_portal_telemetry_sink_path(str(log_path), repo_root=REPO_ROOT)
        if os.open not in os.supports_dir_fd:
            raise OSError("dir_fd is required for portal telemetry sink writes")
        no_follow_flag = getattr(os, "O_NOFOLLOW", 0)
        parent_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | no_follow_flag
        file_flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | no_follow_flag | getattr(os, "O_NONBLOCK", 0)
        expected_parent_stat = os.stat(log_path.parent, follow_symlinks=False)
        with _PORTAL_EVENT_LOG_WRITE_LOCK:
            parent_fd = os.open(log_path.parent, parent_flags)
            try:
                actual_parent_stat = os.fstat(parent_fd)
                if (
                    actual_parent_stat.st_dev != expected_parent_stat.st_dev
                    or actual_parent_stat.st_ino != expected_parent_stat.st_ino
                ):
                    raise OSError("portal telemetry sink parent changed before open")
                try:
                    existing_file_stat = os.stat(log_path.name, dir_fd=parent_fd, follow_symlinks=False)
                except FileNotFoundError:
                    existing_file_stat = None
                if existing_file_stat is not None and not stat.S_ISREG(existing_file_stat.st_mode):
                    raise OSError("portal telemetry sink target is not a regular file")
                fd = os.open(log_path.name, file_flags, 0o600, dir_fd=parent_fd)
                try:
                    opened_file_stat = os.fstat(fd)
                    if not stat.S_ISREG(opened_file_stat.st_mode):
                        raise OSError("portal telemetry sink is not a regular file")
                    bytes_written = 0
                    while bytes_written < len(encoded_record):
                        chunk_size = os.write(fd, encoded_record[bytes_written:])
                        if chunk_size <= 0:
                            raise OSError("short write while appending portal telemetry")
                        bytes_written += chunk_size
                finally:
                    os.close(fd)
            finally:
                os.close(parent_fd)
    except (OSError, _portal_path_security.PathSecurityValidationError):
        LOGGER.warning(
            "failed to persist portal event telemetry to %s",
            log_path,
            exc_info=True,
        )


def _record_portal_rum(payload: Dict[str, Any], request: Request) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    event_type = str(payload.get("event_type") or "").strip().lower()
    if event_type not in PORTAL_ALLOWED_RUM_EVENT_TYPES:
        return None, "invalid_event_type"

    route = str(payload.get("route") or "").strip()
    if route not in PORTAL_ALLOWED_RUM_ROUTES:
        return None, "invalid_route"

    view = str(payload.get("view") or "").strip().lower()
    if view not in PORTAL_ALLOWED_RUM_VIEWS:
        return None, "invalid_view"

    unit = str(payload.get("unit") or "").strip().lower()
    if unit not in PORTAL_ALLOWED_RUM_UNITS:
        return None, "invalid_unit"

    value = payload.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None, "invalid_value"
    try:
        numeric_value = float(value)
    except OverflowError:
        return None, "invalid_value"
    if not math.isfinite(numeric_value) or numeric_value < 0:
        return None, "invalid_value"

    metric = str(payload.get("metric") or "").strip().lower()
    allowed_metrics = PORTAL_ALLOWED_RUM_METRICS.get(event_type)
    if allowed_metrics is None:
        # Defense-in-depth: unknown event types already fail PORTAL_ALLOWED_RUM_EVENTS
        # above, but if the metric allowlist is missing the event is not acceptable.
        return None, "invalid_metric"
    if allowed_metrics:
        if metric not in allowed_metrics:
            return None, "invalid_metric"
    elif metric:
        # An empty allowlist means "this event type carries no metric"; reject
        # any caller-supplied token rather than silently accepting it.
        return None, "invalid_metric"

    actor = _portal_actor_from_request(request)
    cohort_key = _portal_rollout_cohort_key(actor)
    trace_context = _portal_request_trace_context(request)
    record = {
        "schema": "tp.orchestrator.portal_rum.v1",
        "timestamp": int(time.time()),
        "event_type": event_type,
        "route": route,
        "view": view,
        "metric": metric,
        "value": round(numeric_value, 4),
        "unit": unit,
        "metadata": _portal_sanitize_metadata(payload.get("metadata")),
        "trace_id": trace_context.trace_id,
        "cohort_bucket": _stable_rollout_bucket(cohort_key),
        "auth_mode": _portal_rum_auth_mode(request),
    }
    if LOGGER.isEnabledFor(logging.DEBUG):
        LOGGER.debug("portal_rum %s", json.dumps(record, sort_keys=True))
    return record, None


def _is_mutating_job_endpoint(method: str, path: str) -> bool:
    if method != "POST":
        return False
    if path in {"/v1/jobs", "/v2/jobs"}:
        return True
    return bool(re.fullmatch(r"/v[12]/jobs/[^/]+/cancel", path))


def _is_job_events_endpoint(path: str) -> bool:
    return bool(re.fullmatch(r"/v[12]/jobs/[^/]+/events", path))


def _is_protected_job_endpoint(path: str) -> bool:
    return path in {"/v1/jobs", "/v2/jobs"} or path.startswith(
        ("/v1/jobs/", "/v2/jobs/", "/v1/job-submissions/", "/v2/job-submissions/")
    )


def _is_protected_api_key_endpoint(path: str) -> bool:
    normalized_path = path.rstrip("/") or "/"
    if _is_protected_job_endpoint(normalized_path) or normalized_path.startswith("/v1/uploads/staging/receipts/"):
        return True
    return normalized_path in {
        "/v1/config-metadata",
        "/v1/config-preview",
        "/v1/portal/events",
        PORTAL_OUTPUT_DIRECTORY_ROUTE,
        "/v1/portal/rum",
        "/v1/uploads/staging",
    }


def _job_api_key_enforced() -> bool:
    return ENFORCE_JOB_API_KEY or bool(API_KEY_SECRET) or PILOT_CONTROL_PLANE_ENABLED


def _extract_client_ip(request: Request) -> str:
    peer_ip = request.client.host if request.client and request.client.host else None
    trust_forwarded = TRUST_X_FORWARDED_FOR or (peer_ip in TRUSTED_PROXY_IPS if peer_ip else False)

    if trust_forwarded:
        forwarded_for = request.headers.get("x-forwarded-for", "")
        if forwarded_for:
            first = forwarded_for.split(",")[0].strip()
            if first:
                return first

    if peer_ip:
        return peer_ip
    return "unknown"


class _RateLimitDecision(NamedTuple):
    """Outcome of a rate-limit check, including retry hints for response headers."""

    limited: bool
    retry_after_seconds: int
    reset_epoch_seconds: int


def _is_rate_limited(client_ip: str, now: float) -> _RateLimitDecision:
    if RATE_LIMIT_PER_MINUTE <= 0:
        return _RateLimitDecision(
            limited=False,
            retry_after_seconds=0,
            reset_epoch_seconds=int(now),
        )

    timestamps = RATE_LIMIT_BUCKETS.get(client_ip)
    if timestamps is None:
        timestamps = deque()
        RATE_LIMIT_BUCKETS[client_ip] = timestamps

    cutoff = now - RATE_LIMIT_WINDOW_SECONDS
    while timestamps and timestamps[0] < cutoff:
        timestamps.popleft()

    if len(timestamps) >= RATE_LIMIT_PER_MINUTE:
        # The oldest entry exits the sliding window at oldest + WINDOW; that
        # is when a new request slot frees up for this client. Clamp to >= 1
        # so Retry-After is always a positive integer per HTTP semantics.
        oldest = timestamps[0]
        reset_epoch = oldest + RATE_LIMIT_WINDOW_SECONDS
        retry_after = max(1, math.ceil(reset_epoch - now))
        return _RateLimitDecision(
            limited=True,
            retry_after_seconds=int(retry_after),
            reset_epoch_seconds=int(reset_epoch),
        )

    timestamps.append(now)
    return _RateLimitDecision(
        limited=False,
        retry_after_seconds=0,
        reset_epoch_seconds=int(now + RATE_LIMIT_WINDOW_SECONDS),
    )


def _rate_limit_response_headers(
    *,
    limit: int,
    remaining: int,
    retry_after: int,
    reset_epoch: int,
) -> Dict[str, str]:
    """Build the standard rate-limit response header set for a 429 reply.

    Header set (additive, envelope-compatible):
      Retry-After          integer seconds (>= 1)
      X-RateLimit-Limit    integer request/concurrency limit (>= 0)
      X-RateLimit-Remaining integer requests left in window (>= 0)
      X-RateLimit-Reset    unix epoch seconds when the window/slot frees up
    """
    safe_retry_after = max(1, int(retry_after))
    safe_limit = max(0, int(limit))
    safe_remaining = max(0, int(remaining))
    safe_reset = max(0, int(reset_epoch))
    return {
        "Retry-After": str(safe_retry_after),
        "X-RateLimit-Limit": str(safe_limit),
        "X-RateLimit-Remaining": str(safe_remaining),
        "X-RateLimit-Reset": str(safe_reset),
    }


def _has_valid_api_key(request: Request) -> bool:
    if not API_KEY_SECRET:
        return True

    provided = request.headers.get(API_KEY_HEADER, "")
    if not provided:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
    if not provided and ALLOW_SSE_QUERY_API_KEY and _is_job_events_endpoint(request.url.path):
        provided = request.query_params.get("api_key", "").strip()

    if not provided:
        return False
    # Compare bytes: hmac.compare_digest raises TypeError for str operands that
    # contain non-ASCII characters, which any client can send in a header.
    return hmac.compare_digest(
        provided.encode("utf-8", "surrogatepass"),
        API_KEY_SECRET.encode("utf-8", "surrogatepass"),
    )


def _enforce_content_length_limit(request: Request) -> Optional[JSONResponse]:
    if request.method not in {"POST", "PUT", "PATCH"}:
        return None

    content_length = request.headers.get("content-length")
    if not content_length:
        return None
    try:
        size = int(content_length)
    except ValueError:
        if _is_versioned_api_path(request.url.path):
            return _error_response(
                400,
                code="INVALID_ARGUMENT",
                message=("invalid Content-Length header. " "Please ensure the header is a valid integer."),
                details={
                    "path": request.url.path,
                    "field": "content-length",
                },
            )
        return JSONResponse(
            status_code=400,
            content={"detail": "invalid Content-Length header"},
        )

    limit_bytes = _request_body_limit_bytes(request.url.path)
    if size > limit_bytes:
        if _is_versioned_api_path(request.url.path):
            return _error_response(
                413,
                code="REQUEST_TOO_LARGE",
                message=_request_too_large_message(request.url.path),
                details={
                    "path": request.url.path,
                    "max_request_bytes": limit_bytes,
                },
            )
        return JSONResponse(
            status_code=413,
            content={
                "detail": _request_too_large_message(request.url.path),
            },
        )
    return None


def _install_stream_body_limit(request: Request) -> None:
    if request.method not in {"POST", "PUT", "PATCH"}:
        return
    if getattr(
        request.state,
        "_tp_body_limit_installed",
        False,
    ):
        return

    original_receive = getattr(
        request,
        "_receive",
        None,
    )
    if original_receive is None:
        return
    limit_bytes = _request_body_limit_bytes(request.url.path)

    async def limited_receive() -> Dict[str, Any]:
        message = await original_receive()
        if message.get("type") == "http.request":
            body = message.get("body", b"") or b""
            consumed = getattr(
                request.state,
                "_tp_body_bytes_received",
                0,
            )
            consumed += len(body)
            request.state._tp_body_bytes_received = consumed
            if consumed > limit_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=_request_too_large_message(request.url.path),
                )
        return message

    setattr(request, "_receive", limited_receive)
    request.state._tp_body_limit_installed = True


_sanitized_child_env = _execution_process._sanitized_child_env


_LAST_EVENT_AT_ALWAYS_FLUSH_EVENTS = {
    "artifact",
    "artifact_deleted",
    "artifact_deletion_failed",
    "done",
    "state",
}


def _should_flush_last_event_at(job_id: str, event: str, event_at: float) -> bool:
    if event in _LAST_EVENT_AT_ALWAYS_FLUSH_EVENTS:
        return True
    if JOB_LAST_EVENT_FLUSH_INTERVAL_SECONDS <= 0:
        return True
    last_flushed_at = _LAST_EVENT_PERSISTED_AT.get(job_id)
    return last_flushed_at is None or event_at - last_flushed_at >= JOB_LAST_EVENT_FLUSH_INTERVAL_SECONDS


async def _publish_event(
    job_id: str,
    event: str,
    data: Dict[str, Any],
) -> None:
    event_at = _now()
    event_seq: Optional[int] = None
    event_data = deepcopy(data)
    try:
        stored_event = await _job_event_store().append(
            job_id,
            event,
            event_data,
            created_at=event_at,
        )
        event_seq = stored_event.seq
    except Exception:  # noqa: BLE001 - live fanout must not fail on replay persistence lag
        LOGGER.debug("job event-store append skipped/failed for %s event=%s", job_id, event, exc_info=True)

    job = JOBS.get(job_id)
    if job is not None:
        job.last_event_at = event_at
    if _should_flush_last_event_at(job_id, event, event_at):
        try:
            await _job_repository().update(job_id, last_event_at=event_at)
        except Exception:  # noqa: BLE001 - event fanout must not fail on persistence lag
            LOGGER.debug("job repository last_event_at update skipped/failed for %s", job_id, exc_info=True)
        else:
            _LAST_EVENT_PERSISTED_AT[job_id] = event_at

    subscribers = EVENT_SUBSCRIBERS.get(job_id)
    if not subscribers:
        return

    payload: Dict[str, Any] = {"event": event, "data": event_data}
    if event_seq is not None:
        payload["id"] = event_seq
    stale_subscribers: List[str] = []
    for subscriber_id, queue in list(subscribers.items()):
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(deepcopy(payload))
        except asyncio.QueueFull:
            continue
        except RuntimeError:
            stale_subscribers.append(subscriber_id)

    for subscriber_id in stale_subscribers:
        subscribers.pop(subscriber_id, None)


def _owned_process_group_id(proc: asyncio.subprocess.Process) -> Optional[int]:
    return _execution_process._owned_process_group_id(proc, os_module=os)


def _signal_process_tree(proc: asyncio.subprocess.Process, sig: int) -> bool:
    return _execution_process._signal_process_tree(proc, sig, os_module=os)


async def _terminate_process(proc: asyncio.subprocess.Process, grace_seconds: float = CANCEL_GRACE_SECONDS) -> None:
    await _execution_process._terminate_process(proc, grace_seconds, os_module=os)


async def _request_cancel(job: Job) -> None:
    if _uses_dispatch_authority():
        try:
            records = get_operational_record_store()
            locator = await records.get_locator(job.id)
            if locator is None:
                raise _JobRepositoryUnavailable("job has no dispatch authority")
            await records.cancel_dispatch(job.id, locator.tenant_id)
        except Exception as exc:
            raise _JobRepositoryUnavailable("dispatch cancellation authority unavailable") from exc
        job.cancel_requested = True
        with suppress(Exception):
            await get_queue_broker().cancel(job.id)
        if job.proc is not None and (job.proc.returncode is None or _owned_process_group_id(job.proc) is not None):
            if job.terminate_task is None or job.terminate_task.done():
                job.terminate_task = asyncio.create_task(_terminate_process(job.proc))
        await _flush_operational_outbox_best_effort()
        record = await _load_job_record(job.id)
        if record is not None:
            job.state, job.finished_at, job.done_published_at = record.state, record.finished_at, record.done_published_at
            job.exit_code, job.error = record.exit_code, record.error
        return
    already_requested = job.cancel_requested
    job.cancel_requested = True
    if not already_requested:
        await _persist_job_fields(job, cancel_requested=True)

    # Broker-mediated cancel (Phases 2.C/2.E). Route through
    # ``broker.cancel`` so:
    #   - queued (pre-lease) jobs are dropped from the broker's FIFO
    #     atomically; the orchestrator publishes the terminal
    #     cancelled-done event here because no worker will ever see
    #     this job_id.
    #   - leased (in-flight) jobs surface ``LeaseStatus.cancelled``
    #     via the worker's next heartbeat, which sets the executor's
    #     cancellation_event bridge in ``_orchestrator_job_executor``.
    #     The bridge sets ``Job.cancel_requested`` and immediately
    #     schedules termination, including while stdout is silent.
    try:
        broker = get_queue_broker()
    except Exception:  # noqa: BLE001 - broker construction is best-effort
        # Now that broker dispatch is the only execution path, a
        # construction failure here means the cancel cannot reach a
        # potentially-running job. Log so misconfiguration / outages
        # surface in production logs instead of looking like
        # successful cancels; the handler still completes (the
        # in-process Job is marked ``cancel_requested=True`` above so
        # any local cleanup paths still observe the intent).
        LOGGER.exception("queue broker unavailable; skipping broker-mediated cancel for job %s", job.id)
        broker = None
    if broker is not None:
        try:
            broker_knew_job = await broker.cancel(job.id)
        except Exception:  # noqa: BLE001 - cancel is best-effort
            LOGGER.exception("broker cancel failed for job %s", job.id)
            broker_knew_job = False
        if broker_knew_job:
            # Distinguish pre-lease vs in-flight by inspecting the
            # broker AFTER cancel(): the memory + Redis backends
            # both clear queued entries atomically on pre-lease
            # cancel and leave the lease entry intact on in-flight
            # cancel (only flipping cancellation_requested). The
            # post-cancel ``leased_job_ids`` is therefore the
            # atomic source of truth — no acquire-during-cancel
            # race can sneak a job past us here.
            try:
                still_leased = job.id in await broker.leased_job_ids()
            except Exception:  # noqa: BLE001 - inspection is best-effort
                LOGGER.exception("broker leased_job_ids failed after cancel for job %s", job.id)
                still_leased = True  # be conservative: assume worker has it
            if not still_leased:
                # Pre-lease cancel: no worker will publish the
                # terminal done event for this job — the
                # orchestrator does it. ``_publish_cancellation_terminal``
                # is itself idempotent against an already-finished
                # Job, so the narrow worker-released-between-cancel-
                # and-check window collapses to a no-op.
                await _publish_cancellation_terminal(job)
                return

    if job.proc is None or (job.proc.returncode is not None and _owned_process_group_id(job.proc) is None):
        return

    if not already_requested:
        try:
            await _publish_event(
                job.id,
                "state",
                {
                    "id": job.id,
                    "state": job.state,
                    "cancel_requested": True,
                },
            )
        except Exception:  # noqa: BLE001 - event publish is best-effort
            pass

    if job.terminate_task is None or job.terminate_task.done():
        job.terminate_task = asyncio.create_task(_terminate_process(job.proc))


def _job_output_dir(job: Job | JobRecord) -> Optional[Path]:
    fence = current_dispatch_fence()
    if fence is not None and fence.locator.job_id == job.id:
        return Path(fence.output_root)
    output_dir = _job_requested_output_dir(job)
    if not output_dir:
        return None
    try:
        return _resolve_allowed_request_path(output_dir, ALLOWED_OUTPUT_ROOTS)
    except ValueError:
        return None


def _job_requested_output_dir(job: Job | JobRecord) -> str:
    request_payload = (
        job.effective_request if isinstance(job.effective_request, dict) and job.effective_request else job.request
    )
    args = request_payload.get("args") if isinstance(request_payload, dict) else None
    if not isinstance(args, dict):
        return ""
    return str(
        _pick(args, "output_dir", "outputDir", default=""),
    ).strip()


def _resolve_portal_asset(asset_path: str) -> PortalAssetSpec:
    normalized = str(asset_path or "").strip()
    if not normalized:
        raise FileNotFoundError("missing portal asset path")

    try:
        candidate = PORTAL_ASSET_MANIFEST[normalized]
    except KeyError as exc:
        raise FileNotFoundError("portal asset not found") from exc

    if not candidate.path.is_file():
        raise FileNotFoundError("portal asset not found")
    return candidate


_infer_artifact_type = _portal_job_artifacts._infer_artifact_type
_artifact_content_type = _portal_job_artifacts._artifact_content_type
_artifact_media_kind = _portal_job_artifacts._artifact_media_kind
_artifact_is_previewable = _portal_job_artifacts._artifact_is_previewable
_BROWSER_PREVIEWABLE_MIME_TYPES = _portal_job_artifacts._BROWSER_PREVIEWABLE_MIME_TYPES
_artifact_is_browser_previewable = _portal_job_artifacts._artifact_is_browser_previewable
_artifact_preview_proxy_path = _portal_job_artifacts._artifact_preview_proxy_path
_add_artifact_preview_proxy_lookup = _portal_job_artifacts._add_artifact_preview_proxy_lookup
_safe_artifact_attachment_filename = _portal_job_artifacts._safe_artifact_attachment_filename
_artifact_response_headers = _portal_job_artifacts._artifact_response_headers
_artifact_display_label = _portal_job_artifacts._artifact_display_label
_STEM_NOISE_RE = _portal_job_artifacts._STEM_NOISE_RE
_artifact_compare_group = _portal_job_artifacts._artifact_compare_group
_artifact_display_hint = _portal_job_artifacts._artifact_display_hint
_artifact_url = _portal_job_artifacts._artifact_url
_coerce_nonnegative_int = _portal_job_artifacts._coerce_nonnegative_int
_captioning_artifact_counts_from_paths = _portal_job_artifacts._captioning_artifact_counts_from_paths
_captioning_artifact_counts_from_run_card = _portal_job_artifacts._captioning_artifact_counts_from_run_card
_captioning_artifact_counts_from_job_artifacts = _portal_job_artifacts._captioning_artifact_counts_from_job_artifacts


def _artifact_fingerprint(
    path: Path,
    size_bytes: Optional[int],
) -> Tuple[Optional[str], str]:
    return _portal_job_artifacts._artifact_fingerprint(
        path,
        size_bytes,
        max_bytes=ARTIFACT_FINGERPRINT_MAX_BYTES,
        chunk_bytes=_ARTIFACT_FINGERPRINT_CHUNK_BYTES,
    )


def _serialize_indexed_artifact(
    *,
    job_id: str,
    relative_path: str,
    path: Path,
) -> Dict[str, Any]:
    return _portal_job_artifacts._serialize_indexed_artifact(
        job_id=job_id,
        relative_path=relative_path,
        path=path,
        fingerprint_max_bytes=ARTIFACT_FINGERPRINT_MAX_BYTES,
        fingerprint_chunk_bytes=_ARTIFACT_FINGERPRINT_CHUNK_BYTES,
    )


_fastvlm_model_role_from_value = _execution_summary._fastvlm_model_role_from_value


_normalize_fastvlm_run_status = _execution_summary._normalize_fastvlm_run_status


def _requested_fastvlm_captioning_status(job: Job) -> Optional[Dict[str, Any]]:
    args: Mapping[str, Any] = {}
    for request in (job.effective_request, job.request):
        candidate = request.get("args") if isinstance(request, Mapping) else None
        if isinstance(candidate, Mapping) and candidate:
            args = candidate
            break
    if not args:
        return None
    enabled = _as_bool(_pick(args, "vlm_captioning_enabled", "vlmCaptioningEnabled", default=False), False)
    if not enabled:
        return None
    model = str(_pick(args, "vlm_captioning_model", "vlmCaptioningModel", default="default") or "default").strip()
    backend = str(_pick(args, "vlm_captioning_backend", "vlmCaptioningBackend", default="fastvlm") or "fastvlm").strip()
    return _normalize_fastvlm_run_status(
        {
            "enabled": True,
            "status": "requested",
            "backend": backend,
            "model_role": _fastvlm_model_role_from_value(model),
            "model_id": None,
            "model_path": model if "/" in model or "\\" in model or model.startswith(".") else None,
            "used_for_quality_gate": False,
        },
        requested=True,
    )


def _load_bounded_json_object(path: Path, *, max_bytes: int = JOB_RUN_SUMMARY_MAX_BYTES) -> Optional[Dict[str, Any]]:
    return _portal_job_artifacts._load_bounded_json_object(path, max_bytes=max_bytes)


def _load_bounded_run_card_payload(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    return _portal_job_artifacts._load_bounded_run_card_payload(
        path,
        max_bytes=JOB_RUN_SUMMARY_MAX_BYTES,
    )


_summarize_run_card_payload = _execution_summary._summarize_run_card_payload


_summarize_batch_manifest_payload = _execution_summary._summarize_batch_manifest_payload


_artifact_batch_hint = _portal_job_artifacts._artifact_batch_hint
_artifact_recency_key = _portal_job_artifacts._artifact_recency_key
_find_newest_artifact_path = _portal_job_artifacts._find_newest_artifact_path
_resolve_artifact_path_within_output_dir = _portal_job_artifacts._resolve_artifact_path_within_output_dir


def _resolve_job_run_metadata(job: Job) -> Optional[JobRunMetadata]:
    return _portal_job_artifacts._resolve_job_run_metadata(
        _job_output_dir(job),
        max_bytes=JOB_RUN_SUMMARY_MAX_BYTES,
    )


def _build_scoped_job_artifacts(
    *,
    job: Job,
    output_dir: Path,
    candidate_paths: List[Path],
) -> Tuple[List[Dict[str, Any]], Dict[str, Path], bool]:
    return _portal_job_artifacts._build_scoped_job_artifacts(
        job_id=job.id,
        output_dir=output_dir,
        candidate_paths=candidate_paths,
        max_indexed_artifacts=MAX_INDEXED_ARTIFACTS,
        fingerprint_max_bytes=ARTIFACT_FINGERPRINT_MAX_BYTES,
        fingerprint_chunk_bytes=_ARTIFACT_FINGERPRINT_CHUNK_BYTES,
    )


def _build_scoped_job_artifacts_from_run_metadata(
    job: Job,
    metadata: JobRunMetadata,
) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Path], bool]]:
    return _portal_job_artifacts._build_scoped_job_artifacts_from_run_metadata(
        job_id=job.id,
        metadata=metadata,
        max_indexed_artifacts=MAX_INDEXED_ARTIFACTS,
        fingerprint_max_bytes=ARTIFACT_FINGERPRINT_MAX_BYTES,
        fingerprint_chunk_bytes=_ARTIFACT_FINGERPRINT_CHUNK_BYTES,
    )


def _job_run_window(job: Job) -> Tuple[Optional[float], Optional[float]]:
    """Return the ``(not_before, not_after)`` window in which ``job``'s runner could write files.

    A request-supplied ``output_dir`` may be shared with other jobs and with
    operator files. Artifact indexing, run-card lookup and artifact deletion
    therefore only accept paths created or changed between this job's runner
    start and its completion. A job that was never launched owns nothing, which
    the empty ``(inf, None)`` window expresses. ``(None, None)`` leaves the
    lookup unbounded: a fenced attempt root is created empty for exactly one
    attempt, and a record that reports a runner outcome without a recorded start
    carries no window to apply.
    """

    fence = current_dispatch_fence()
    if fence is not None and fence.locator.job_id == job.id:
        return None, None
    if job.started_at is not None:
        return job.started_at, job.finished_at
    if job.state in _UNLAUNCHED_JOB_STATES:
        return math.inf, None
    return None, None


def _refresh_job_run_summary(job: Job) -> Dict[str, Any]:
    not_before, not_after = _job_run_window(job)
    return _execution_summary.refresh_job_run_summary(
        job,
        _job_output_dir(job),
        not_before=not_before,
        not_after=not_after,
    )


def _serialized_job_run_summary(job: Job) -> Optional[Dict[str, Any]]:
    # The runner derives ``run_summary`` (and any ``partial`` promotion) once,
    # when it finalizes the job, and persists both. Read paths only project that
    # record: re-deriving it here re-read the output directory on every list,
    # detail and SSE request and let a later run into the same directory rewrite
    # the status of a job that had already finished. Recovery guidance for known
    # historical failures is still projected, from the job's own log tail alone.
    annotate_job_failure(job)
    summary = dict(job.run_summary) if isinstance(job.run_summary, dict) and job.run_summary else {}
    if job.state in ACTIVE_JOB_STATES:
        requested_status = _requested_fastvlm_captioning_status(job)
        if requested_status is not None:
            summary["captioning_status"] = requested_status
    return summary or None


def _validate_resolved_job_artifact_path(
    job: Job,
    resolved_artifact: Path,
) -> tuple[Path, Path, str]:
    return _portal_job_artifacts._validate_resolved_job_artifact_path(
        _job_output_dir(job),
        resolved_artifact,
    )


_normalize_artifact_relative_path = _portal_job_artifacts._normalize_artifact_relative_path


def _hydrate_artifact_lookup_from_items(job: Job) -> Dict[str, Path]:
    items = job.artifacts.get("items") if isinstance(job.artifacts, dict) else None
    if not isinstance(items, list) or not items:
        return {}

    output_dir = _job_output_dir(job)
    if output_dir is None:
        return {}

    lookup = _portal_job_artifacts._hydrate_artifact_lookup_from_items(
        items=items,
        output_dir=output_dir,
    )
    job.artifact_lookup = lookup
    return lookup


def _index_job_artifacts(
    job: Job,
    *,
    not_before: Optional[float] = None,
    not_after: Optional[float] = None,
) -> List[Dict[str, Any]]:
    result = _portal_job_artifacts._index_job_artifacts(
        job_id=job.id,
        output_dir=_job_output_dir(job),
        job_request=job.effective_request or job.request,
        max_indexed_artifacts=MAX_INDEXED_ARTIFACTS,
        fingerprint_max_bytes=ARTIFACT_FINGERPRINT_MAX_BYTES,
        fingerprint_chunk_bytes=_ARTIFACT_FINGERPRINT_CHUNK_BYTES,
        run_summary_max_bytes=JOB_RUN_SUMMARY_MAX_BYTES,
        not_before=not_before,
        not_after=not_after,
    )
    job.artifacts = result.artifacts
    job.artifact_lookup = result.artifact_lookup
    return result.items


def _index_job_run_artifacts(job: Job) -> List[Dict[str, Any]]:
    """Index only what ``job``'s own run left in its output directory.

    Every path that indexes on behalf of a real job (runner finalization and the
    first artifact fetch of an unindexed job) goes through here, so files that
    other runs or the operator keep in a shared ``output_dir`` never become this
    job's to serve, mirror or delete.
    """

    not_before, not_after = _job_run_window(job)
    return _index_job_artifacts(job, not_before=not_before, not_after=not_after)


def _artifact_store() -> ArtifactStore:
    from transformation_portal.orchestrator.photographic_admission import current_review_lease

    lease = current_review_lease.get()
    if lease is not None and lease.cost.native_resource_qualification is not None:
        from transformation_portal.orchestrator.artifact_store.local import LocalArtifactStore
        from transformation_portal.orchestrator.artifact_store.s3 import S3ArtifactStore

        # The qualified operation owns this exact server-selected provider.
        # Never switch to an unqualified publisher across an awaited read/write.
        if lease.released or type(lease.native_artifact_store) not in (LocalArtifactStore, S3ArtifactStore):
            raise RuntimeError("Qualified native artifact authority is unavailable")
        return lease.native_artifact_store
    return get_artifact_store()


def _artifact_lifecycle(job: Job) -> Dict[str, Any]:
    if not isinstance(job.artifacts, dict):
        job.artifacts = {}
    raw_lifecycle = job.artifacts.get(_ARTIFACT_LIFECYCLE_KEY)
    if isinstance(raw_lifecycle, dict):
        return raw_lifecycle
    lifecycle: Dict[str, Any] = {}
    job.artifacts[_ARTIFACT_LIFECYCLE_KEY] = lifecycle
    return lifecycle


def _ensure_artifact_lifecycle(
    job: Job,
    *,
    backend: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    lifecycle = _artifact_lifecycle(job)
    timestamp = float(now if now is not None else job.finished_at or _now())
    created_at = lifecycle.get("created_at")
    if not isinstance(created_at, (int, float)):
        lifecycle["created_at"] = timestamp
        created_at = timestamp
    lifecycle.setdefault("expires_at", float(created_at) + ARTIFACT_RETENTION_SECONDS)
    lifecycle.setdefault("retention_policy", f"{ARTIFACT_RETENTION_SECONDS}s_after_created")
    if backend:
        lifecycle["artifact_store_backend"] = backend
    lifecycle.setdefault("deletion_status", "available")
    return lifecycle


def _artifacts_deleted(job: Job) -> bool:
    if not isinstance(job.artifacts, dict):
        return False
    lifecycle = job.artifacts.get(_ARTIFACT_LIFECYCLE_KEY)
    return isinstance(lifecycle, dict) and bool(lifecycle.get("deleted_at"))


def _artifact_relative_path_from_url(url: Any) -> Optional[str]:
    raw = str(url or "").strip()
    marker = "/artifacts/"
    if marker not in raw:
        return None
    try:
        return _normalize_artifact_relative_path(unquote(raw.split(marker, 1)[1]))
    except (
        InvalidArtifactPathError,
        AbsoluteArtifactPathError,
        ArtifactPathOutsideJobOutputDirError,
        ArtifactPathValidationError,
    ):
        return None


def _artifact_known_relative_paths(job: Job) -> set[str]:
    known = set(job.artifact_lookup.keys())
    items = job.artifacts.get("items") if isinstance(job.artifacts, dict) else None
    if not isinstance(items, list):
        return known
    for item in items:
        if not isinstance(item, Mapping):
            continue
        for key in ("relative_path", "path"):
            raw_path = item.get(key)
            if raw_path is None:
                continue
            try:
                known.add(_normalize_artifact_relative_path(str(raw_path)))
            except (
                InvalidArtifactPathError,
                AbsoluteArtifactPathError,
                ArtifactPathOutsideJobOutputDirError,
                ArtifactPathValidationError,
            ):
                continue
        preview_path = _artifact_relative_path_from_url(item.get("preview_url"))
        if preview_path:
            known.add(preview_path)
    return known


def _artifact_response_headers_for_relative_path(relative_path: str) -> Dict[str, str]:
    return _artifact_response_headers(Path(relative_path))


def _artifact_stream_requested(request: Optional[Request]) -> bool:
    """Select delivery transport only; artifact authorization remains unchanged."""
    return request is not None and request.headers.get("x-tp-artifact-delivery", "").strip().lower() == "stream"


def _artifact_mirror_failed_for_path(job: Job, relative_path: str) -> bool:
    if not isinstance(job.artifacts, dict):
        return False
    lifecycle = job.artifacts.get(_ARTIFACT_LIFECYCLE_KEY)
    if not isinstance(lifecycle, dict) or lifecycle.get("mirror_status") != "failed":
        return False
    failed_paths = lifecycle.get("mirror_failed_paths")
    if not isinstance(failed_paths, list):
        return True
    failed_path_set = {str(path) for path in failed_paths}
    if relative_path in failed_path_set:
        return True
    if lifecycle.get("mirror_failed_paths_complete") is True:
        return False
    return True


async def _persist_job_artifact_metadata(job: Job, *, fail_closed: bool = False) -> bool:
    if _uses_dispatch_authority():
        return True
    try:
        await _job_repository().set_artifacts(job.id, job.artifacts, job.artifact_lookup)
    except _JobRepositoryUnavailable:
        if fail_closed:
            raise
        LOGGER.debug("job artifact metadata persistence skipped/failed for %s", job.id, exc_info=True)
        return False
    except Exception as exc:  # noqa: BLE001 - callers choose fail-open cleanup vs fail-closed routes
        if fail_closed:
            raise _JobRepositoryUnavailable("job repository artifact update failed") from exc
        LOGGER.debug("job artifact metadata persistence skipped/failed for %s", job.id, exc_info=True)
        return False
    _cache_runtime_job(job)
    return True


async def _mirror_job_artifacts_to_store(job: Job, *, fail_closed_on_repository: bool = False) -> bool:
    try:
        store = _artifact_store()
    except Exception as exc:  # noqa: BLE001 - surface through lifecycle/readiness
        _ensure_artifact_lifecycle(job, backend=os.getenv("TP_ARTIFACT_STORE", "local"))
        _artifact_lifecycle(job).update(
            {
                "mirror_status": "failed",
                "mirror_error": "artifact_store_unavailable",
            }
        )
        LOGGER.exception("artifact store unavailable while mirroring job %s", job.id)
        await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
        return False

    if job.artifact_store_mirrored and job.artifact_store_backend == store.backend:
        return True
    if _artifacts_deleted(job):
        return False

    if not job.artifact_lookup:
        _hydrate_artifact_lookup_from_items(job)
    if not job.artifact_lookup:
        return False

    mirrored = 0
    failures: List[str] = []
    storage_job_id = _artifact_storage_job_id(job)
    for relative_path, source_path in sorted(job.artifact_lookup.items()):
        try:
            _, resolved_artifact, normalized_relative_path = _validate_resolved_job_artifact_path(job, source_path)
            if not resolved_artifact.is_file():
                continue
            await store.write_file(
                storage_job_id,
                normalized_relative_path,
                resolved_artifact,
                content_type=_artifact_content_type(resolved_artifact),
            )
            mirrored += 1
        except Exception as exc:  # noqa: BLE001 - continue mirroring independent artifacts
            failures.append(str(relative_path))
            LOGGER.warning(
                "failed to mirror artifact %s for job %s into %s store: %s",
                relative_path,
                job.id,
                store.backend,
                exc,
            )

    lifecycle = _ensure_artifact_lifecycle(job, backend=store.backend)
    lifecycle["mirrored_count"] = mirrored
    if failures:
        lifecycle["mirror_status"] = "failed"
        lifecycle["mirror_failed_paths"] = failures[:10]
        lifecycle["mirror_failed_paths_complete"] = len(failures) <= 10
        await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
        return False
    lifecycle["mirror_status"] = "mirrored"
    lifecycle.pop("mirror_error", None)
    lifecycle.pop("mirror_failed_paths", None)
    lifecycle.pop("mirror_failed_paths_complete", None)
    job.artifact_store_mirrored = True
    job.artifact_store_backend = store.backend
    await _persist_job_artifact_metadata(job, fail_closed=fail_closed_on_repository)
    return True


async def _artifact_store_readiness() -> Dict[str, Any]:
    selected_backend = os.getenv("TP_ARTIFACT_STORE", "local").strip().lower() or "local"
    try:
        store = _artifact_store()
        prefix = ""
        if hasattr(store, "key_prefix"):
            prefix = str(getattr(store, "key_prefix"))
        await store.check_ready()
        return {
            "backend": store.backend,
            "configured": True,
            "prefix": prefix,
            "signed_urls": store.backend == "s3",
        }
    except Exception as exc:  # noqa: BLE001 - readiness must surface config/client failures
        LOGGER.exception("artifact store readiness check failed")
        return {
            "backend": selected_backend,
            "configured": False,
            "prefix": os.getenv("TP_ARTIFACT_PREFIX", "").strip(),
            "signed_urls": False,
            "error": "artifact_store_unavailable",
        }


def _job_api_prefix(api_version: str = "v1") -> str:
    return "/v2/jobs" if str(api_version) == "v2" else "/v1/jobs"


def _job_events_url(job_id: str, *, api_version: str = "v1") -> str:
    return f"{_job_api_prefix(api_version)}/{job_id}/events"


def _serialize_job(job: Job, *, include_logs: bool = True, api_version: str = "v1") -> Dict[str, Any]:
    run_summary = _serialized_job_run_summary(job)
    data = {
        "id": job.id,
        "pipeline": str(job.request.get("pipeline") or ""),
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "state": job.state,
        "progress": job.progress,
        "exit_code": job.exit_code,
        "events_url": _job_events_url(job.id, api_version=api_version),
        "artifacts": job.artifacts,
        "error": job.error,
        "run_summary": run_summary,
        "last_event_at": job.last_event_at,
    }
    if include_logs:
        data["logs_tail"] = job.logs_tail[-STATUS_LOG_LIMIT:]
    return data


def _path_arg(
    args: Dict[str, Any],
    *keys: str,
    default: str,
    allowed_roots: List[Path],
) -> str:
    value = _pick(args, *keys, default=default)
    text = str(value or "").strip()
    return _validate_path_against_roots(text or default, allowed_roots)


def _int_arg(
    args: Dict[str, Any],
    *keys: str,
    default: int,
    minimum: int = 0,
) -> int:
    value = _pick(args, *keys, default=None)
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Invalid archive integer option") from None
    if parsed < minimum:
        raise ValueError("Invalid archive integer option")
    return parsed


def _archive_gate_argv(
    pipeline: str,
    args: Dict[str, Any],
    input_dir: str,
    output_dir: str,
) -> List[str]:
    if not ARCHIVE_GOVERNANCE_SCRIPT.is_file():
        raise ValueError("Archive governance runner unavailable")

    default_command = ARCHIVE_GATE_DEFAULT_COMMANDS[pipeline]
    command = str(
        _pick(
            args,
            "archive_command",
            "archiveCommand",
            default=default_command,
        )
        or ""
    ).strip()
    if command not in ARCHIVE_GATE_ALLOWED_COMMANDS[pipeline]:
        raise ValueError("Invalid archive_command")

    manifest_default = str(Path(output_dir) / "archive_manifest_v2.jsonl")
    rights_manifest_default = str(Path(output_dir) / "archive_manifest_v2.rights.jsonl")
    argv = [sys.executable, str(ARCHIVE_GOVERNANCE_SCRIPT), "--json", command]

    if command == "fixity-scan":
        archive_index = _path_arg(
            args,
            "archive_index",
            "archiveIndex",
            default=str(Path(output_dir) / "archive_index_normalized.csv.gz"),
            allowed_roots=ALLOWED_PATH_ROOTS,
        )
        archive_root = _path_arg(
            args,
            "archive_root",
            "archiveRoot",
            default=input_dir,
            allowed_roots=ALLOWED_INPUT_ROOTS,
        )
        out_dir = _path_arg(
            args,
            "out_dir",
            "outDir",
            default=output_dir,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        workers = _int_arg(args, "workers", default=1, minimum=1)

        argv.extend(
            [
                "--archive-index",
                archive_index,
                "--archive-root",
                archive_root,
                "--out-dir",
                out_dir,
                "--workers",
                str(workers),
            ]
        )
        argv.extend(["--strict", "--strict-identity"])
        validate_schemas = _pick(args, "validate_schemas", "validateSchemas")
        if validate_schemas is not None:
            flag = "--validate-schemas" if _as_bool(validate_schemas, default=True) else "--no-validate-schemas"
            argv.append(flag)

    elif command == "fixity-verify":
        hash_manifest = _path_arg(
            args,
            "hash_manifest",
            "hashManifest",
            default=str(Path(output_dir) / "hash_manifest.csv.gz"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        archive_root = _path_arg(
            args,
            "archive_root",
            "archiveRoot",
            default=input_dir,
            allowed_roots=ALLOWED_INPUT_ROOTS,
        )
        report_path = _path_arg(
            args,
            "report_path",
            "reportPath",
            default=str(Path(output_dir) / "verification_report.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        verify_sample = _int_arg(
            args,
            "verify_sample",
            "verifySample",
            default=0,
            minimum=0,
        )
        workers = _int_arg(args, "workers", default=1, minimum=1)

        argv.extend(
            [
                "--hash-manifest",
                hash_manifest,
                "--archive-root",
                archive_root,
                "--report-path",
                report_path,
                "--verify-sample",
                str(verify_sample),
                "--workers",
                str(workers),
            ]
        )

    elif command == "manifest-build":
        archive_index = _path_arg(
            args,
            "archive_index",
            "archiveIndex",
            default=str(Path(output_dir) / "archive_index_normalized.csv.gz"),
            allowed_roots=ALLOWED_PATH_ROOTS,
        )
        hash_manifest = _path_arg(
            args,
            "hash_manifest",
            "hashManifest",
            default=str(Path(output_dir) / "hash_manifest.csv.gz"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        archive_root = _path_arg(
            args,
            "archive_root",
            "archiveRoot",
            default=input_dir,
            allowed_roots=ALLOWED_INPUT_ROOTS,
        )
        out_jsonl = _path_arg(
            args,
            "out_jsonl",
            "outJsonl",
            default=manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "archive_manifest_v2.summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        collection_id = str(
            _pick(
                args,
                "collection_id",
                "collectionId",
                default="UNSPECIFIED",
            )
            or "UNSPECIFIED"
        ).strip()
        owner = str(_pick(args, "owner", default="UNSPECIFIED") or "UNSPECIFIED").strip()

        argv.extend(
            [
                "--archive-index",
                archive_index,
                "--hash-manifest",
                hash_manifest,
                "--archive-root",
                archive_root,
                "--out-jsonl",
                out_jsonl,
                "--out-summary",
                out_summary,
                "--collection-id",
                collection_id or "UNSPECIFIED",
                "--owner",
                owner or "UNSPECIFIED",
            ]
        )
        rights_jsonl = _pick(args, "rights_jsonl", "rightsJsonl")
        if rights_jsonl:
            validated = _validate_path_against_roots(
                str(rights_jsonl),
                ALLOWED_INPUT_ROOTS,
            )
            argv.extend(["--rights-jsonl", validated])

    elif command == "rights-apply":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        policy_yaml = _path_arg(
            args,
            "policy_yaml",
            "policyYaml",
            default=str(ARCHIVE_RIGHTS_POLICY_ROOT / "rights_flags.yml"),
            allowed_roots=ALLOWED_INPUT_ROOTS,
        )
        out_jsonl = _path_arg(
            args,
            "out_jsonl",
            "outJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "asset_rights.summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--policy-yaml",
                policy_yaml,
                "--out-jsonl",
                out_jsonl,
                "--out-summary",
                out_summary,
            ]
        )

    elif command == "bag-build":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        archive_root = _path_arg(
            args,
            "archive_root",
            "archiveRoot",
            default=input_dir,
            allowed_roots=ALLOWED_INPUT_ROOTS,
        )
        bag_dir = _path_arg(
            args,
            "bag_dir",
            "bagDir",
            default=str(Path(output_dir) / ARCHIVE_BAG_DIR_DEFAULT),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        report_json = _path_arg(
            args,
            "report_json",
            "reportJson",
            default=str(Path(output_dir) / ARCHIVE_BAG_REPORT_DEFAULT),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        source_organization = str(
            _pick(
                args,
                "source_organization",
                "sourceOrganization",
                default="UNSPECIFIED",
            )
            or "UNSPECIFIED"
        ).strip()
        validate_with_bagit = _pick(
            args,
            "validate_with_bagit_python",
            "validateWithBagitPython",
        )
        if validate_with_bagit is None:
            validate_with_bagit = _pick(args, "sign")

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--archive-root",
                archive_root,
                "--bag-dir",
                bag_dir,
                "--report-json",
                report_json,
                "--source-organization",
                source_organization or "UNSPECIFIED",
            ]
        )
        if _as_bool(validate_with_bagit, default=False):
            argv.append("--validate-with-bagit-python")

    elif command == "bag-validate":
        bag_dir = _path_arg(
            args,
            "bag_dir",
            "bagDir",
            default=str(Path(output_dir) / "bag"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        report_json = _path_arg(
            args,
            "report_json",
            "reportJson",
            default=str(Path(output_dir) / "bag_validate_report.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        validate_with_bagit = _pick(
            args,
            "validate_with_bagit_python",
            "validateWithBagitPython",
        )
        if validate_with_bagit is None:
            validate_with_bagit = _pick(args, "sign")

        argv.extend(
            [
                "--bag-dir",
                bag_dir,
                "--report-json",
                report_json,
            ]
        )
        if _as_bool(validate_with_bagit, default=False):
            argv.append("--validate-with-bagit-python")

    elif command == "dedup-plan":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_ledger = _path_arg(
            args,
            "out_ledger",
            "outLedger",
            default=str(Path(output_dir) / "dedup_ledger.csv"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "dedup_summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        approver = str(_pick(args, "approver", default="UNSPECIFIED") or "UNSPECIFIED").strip()

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--out-ledger",
                out_ledger,
                "--out-summary",
                out_summary,
                "--approver",
                approver or "UNSPECIFIED",
            ]
        )

    elif command == "mets-export":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_xml = _path_arg(
            args,
            "out_xml",
            "outXml",
            default=str(Path(output_dir) / "mets_export.xml"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "mets_summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        href_prefix = str(
            _pick(
                args,
                "href_prefix",
                "hrefPrefix",
                default="data",
            )
            or "data"
        ).strip()

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--out-xml",
                out_xml,
                "--out-summary",
                out_summary,
                "--href-prefix",
                href_prefix or "data",
            ]
        )

    elif command == "prov-export":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_prov_jsonld = _path_arg(
            args,
            "out_prov_jsonld",
            "outProvJsonld",
            default=str(Path(output_dir) / "prov.jsonld"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "prov_summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        datetime_field = str(
            _pick(
                args,
                "datetime_field",
                "datetimeField",
                default="modified_utc",
            )
            or "modified_utc"
        ).strip()

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--out-prov-jsonld",
                out_prov_jsonld,
                "--out-summary",
                out_summary,
                "--datetime-field",
                datetime_field or "modified_utc",
            ]
        )

    elif command == "stac-export":
        manifest_jsonl = _path_arg(
            args,
            "manifest_jsonl",
            "manifestJsonl",
            default=rights_manifest_default,
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_prov_jsonld = _path_arg(
            args,
            "out_prov_jsonld",
            "outProvJsonld",
            default=str(Path(output_dir) / "prov.jsonld"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_stac_catalog = _path_arg(
            args,
            "out_stac_catalog",
            "outStacCatalog",
            default=str(Path(output_dir) / "catalog.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_stac_items_dir = _path_arg(
            args,
            "out_stac_items_dir",
            "outStacItemsDir",
            default=str(Path(output_dir) / "stac_items"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        out_summary = _path_arg(
            args,
            "out_summary",
            "outSummary",
            default=str(Path(output_dir) / "stac_summary.json"),
            allowed_roots=ALLOWED_OUTPUT_ROOTS,
        )
        datetime_field = str(
            _pick(
                args,
                "datetime_field",
                "datetimeField",
                default="modified_utc",
            )
            or "modified_utc"
        ).strip()
        require_stac = _pick(
            args,
            "require_stac",
            "requireStac",
        )

        argv.extend(
            [
                "--manifest-jsonl",
                manifest_jsonl,
                "--out-prov-jsonld",
                out_prov_jsonld,
                "--out-stac-catalog",
                out_stac_catalog,
                "--out-stac-items-dir",
                out_stac_items_dir,
                "--out-summary",
                out_summary,
                "--datetime-field",
                datetime_field or "modified_utc",
            ]
        )
        if require_stac is not None:
            flag = "--require-stac" if _as_bool(require_stac, default=False) else "--no-require-stac"
            argv.append(flag)

    return argv


def _argv_from_request(
    payload: Dict[str, Any],
    *,
    execution_args: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """
    Build argv securely (no shell).
    Input validation: allowlist pipeline/backend/quality, require paths.
    """
    pipeline = str(payload.get("pipeline") or "").strip()
    if pipeline not in ALLOWED_PIPELINES:
        raise _PortalValidationReasonError("Unsupported pipeline", reason="unsupported_pipeline")

    if pipeline in MANAGED_PHOTOGRAPHY_PIPELINES:
        raise _PortalValidationReasonError(
            f"{pipeline} requires immutable distributed dispatch", reason="unsupported_pipeline"
        )

    args = execution_args if isinstance(execution_args, dict) else payload.get("args")
    if not isinstance(args, dict):
        args = {}
    if execution_args is None:
        args, _, path_errors = _normalize_operator_payload_paths(str(pipeline), args)
        if path_errors:
            raise _PortalValidationReasonError(
                "Path shorthand traversal disallowed",
                reason="path_shorthand_traversal_disallowed",
            )
    if pipeline == "lux-depth-v3":
        args, _, output_errors = _adapt_deprecated_lux_output_args(args)
        if output_errors:
            raise _PortalValidationReasonError(
                output_errors[0]["message"],
                reason=output_errors[0]["code"],
            )
        try:
            output_bit_depth = _parse_lux_output_bit_depth(_pick(args, "output_bit_depth", "outputBitDepth", default=16))
        except ValueError as exc:
            raise _PortalValidationReasonError(
                "Output bit depth must be 8 or 16.",
                reason="invalid_output_bit_depth",
            ) from exc
        if output_bit_depth not in {8, 16}:
            raise _PortalValidationReasonError(
                "Output bit depth must be 8 or 16.",
                reason="invalid_output_bit_depth",
            )
        args["output_bit_depth"] = output_bit_depth

    input_dir_raw = str(
        _pick(args, "input_dir", "inputDir", default=""),
    ).strip()
    output_dir_raw = str(
        _pick(args, "output_dir", "outputDir", default=""),
    ).strip()
    if not input_dir_raw or not output_dir_raw:
        raise _PortalValidationReasonError(
            "input_dir and output_dir are required",
            reason="missing_required_paths",
        )
    input_dir = _validate_path_against_roots(
        input_dir_raw,
        ALLOWED_INPUT_ROOTS,
    )
    output_dir = _validate_path_against_roots(
        output_dir_raw,
        ALLOWED_OUTPUT_ROOTS,
    )

    def onoff(b: Any) -> str:
        return "on" if _as_bool(b) else "off"

    if pipeline == "lux-depth-v3":
        argv = [
            *_lux_depth_runner_command(),
            "--input-dir",
            input_dir,
            "--output-dir",
            output_dir,
        ]
    else:
        argv = [
            pipeline,
            "--input-dir",
            input_dir,
            "--output-dir",
            output_dir,
        ]

    if _as_bool(_pick(args, "overwrite", default=False)):
        argv.append("--overwrite")

    # Pipeline-specific argument building
    if pipeline == "lux-depth-v3":
        quality = (
            str(
                _pick(
                    args,
                    "quality_tier",
                    "qualityTier",
                    default="standard",
                )
                or "standard"
            )
            .strip()
            .lower()
        )
        backend = _canonical_depth_backend(
            _pick(
                args,
                "depth_backend",
                "depthBackend",
                default="da3",
            )
        )
        preset = str(_pick(args, "preset", default="premium") or "premium").strip() or "premium"
        model_key = ""
        da3_model_spec: Optional[Any] = None
        if backend == "da3":
            model_key = _canonical_da3_model_key(
                _pick(
                    args,
                    "model_key",
                    "modelKey",
                    default=PORTAL_DEFAULT_DA3_MODEL_KEY,
                )
            )
            da3_model_spec = _da3_model_spec_for_portal_key(model_key)
        depth_device_raw = _pick(args, "depth_device", "depthDevice")
        depth_device = str(depth_device_raw).strip() if depth_device_raw is not None else ""
        save_float_depth = _pick(
            args,
            "save_float_depth",
            "saveFloatDepth",
            default=False,
        )
        segmentation_backend = (
            str(
                _pick(
                    args,
                    "segmentation_backend",
                    "segmentationBackend",
                    default="stub",
                )
                or "stub"
            )
            .strip()
            .lower()
        )
        sam2_model_size = (
            str(
                _pick(
                    args,
                    "sam2_model_size",
                    "sam2ModelSize",
                    default="base",
                )
                or "base"
            )
            .strip()
            .lower()
        )
        sam2_checkpoint_path_raw = _pick(
            args,
            "sam2_checkpoint_path",
            "sam2CheckpointPath",
        )
        sam2_tiling_enabled = _pick(
            args,
            "sam2_tiling_enabled",
            "sam2TilingEnabled",
            default=False,
        )
        sam2_tile_size_px_raw = _pick(args, "sam2_tile_size_px", "sam2TileSizePx")
        sam2_overlap_px_raw = _pick(args, "sam2_overlap_px", "sam2OverlapPx")
        sam2_global_pass_longest_side_raw = _pick(
            args,
            "sam2_global_pass_longest_side",
            "sam2GlobalPassLongestSide",
        )
        sam2_max_concurrency_raw = _pick(args, "sam2_max_concurrency", "sam2MaxConcurrency")
        sam2_points_per_side_raw = _pick(args, "sam2_points_per_side", "sam2PointsPerSide")
        sam2_points_per_batch_raw = _pick(args, "sam2_points_per_batch", "sam2PointsPerBatch")
        sam2_pred_iou_thresh_raw = _pick(args, "sam2_pred_iou_thresh", "sam2PredIouThresh")
        sam2_stability_score_thresh_raw = _pick(
            args,
            "sam2_stability_score_thresh",
            "sam2StabilityScoreThresh",
        )
        sam2_crop_n_layers_raw = _pick(args, "sam2_crop_n_layers", "sam2CropNLayers")
        enable_segmentation = _pick(
            args,
            "enable_segmentation",
            "enableSegmentation",
            default=False,
        )
        strict_segmentation = _pick(
            args,
            "strict_segmentation",
            "strictSegmentation",
            default=False,
        )
        segmentation_cache = (
            str(
                _pick(
                    args,
                    "segmentation_cache",
                    "segmentationCache",
                    default="read_write",
                )
                or "read_write"
            )
            .strip()
            .lower()
        )
        enable_reconstruction = _pick(
            args,
            "enable_reconstruction",
            "enableReconstruction",
            default=False,
        )
        grouping_mode = (
            str(
                _pick(
                    args,
                    "grouping_mode",
                    "groupingMode",
                    default="single",
                )
                or "single"
            )
            .strip()
            .lower()
        )
        cameras_sidecar_path_raw = _pick(
            args,
            "cameras_sidecar_path",
            "camerasSidecarPath",
        )
        reconstruction_iterations_raw = _pick(
            args,
            "reconstruction_iterations",
            "reconstructionIterations",
        )
        reconstruction_tier = _pick(
            args,
            "reconstruction_tier",
            "reconstructionTier",
        )
        emit_scene_debug_bundle = _pick(
            args,
            "emit_scene_debug_bundle",
            "emitSceneDebugBundle",
            default=False,
        )
        raw_ingest_mode = _pick(args, "raw_ingest_mode", "rawIngestMode")
        raw_wb_mode = _pick(args, "raw_wb_mode", "rawWbMode")
        raw_demosaic = _pick(args, "raw_demosaic", "rawDemosaic")
        max_workers_raw = _pick(args, "max_workers", "maxWorkers")
        max_gpu_workers_raw = _pick(args, "max_gpu_workers", "maxGpuWorkers")
        log_level_raw = _pick(args, "log_level", "logLevel")

        if quality not in ALLOWED_QUALITY:
            raise _PortalValidationReasonError("Invalid quality_tier", reason="invalid_quality_tier")
        if backend not in ALLOWED_BACKENDS:
            raise _PortalValidationReasonError("Invalid depth_backend", reason="invalid_depth_backend")
        if backend == "da3" and da3_model_spec is None:
            raise _PortalValidationReasonError("Invalid model_key", reason="invalid_model_key")
        if (
            backend == "da3"
            and da3_model_spec is not None
            and bool(getattr(da3_model_spec, "requires_non_commercial_ok", False))
            and not _as_bool(_pick(args, "non_commercial_ok", "nonCommercialOk", default=False), default=False)
        ):
            raise _PortalValidationReasonError(
                "DA3 model requires non-commercial acknowledgment",
                reason="da3_model_non_commercial_required",
            )
        if segmentation_backend not in ALLOWED_SEGMENTATION_BACKENDS:
            raise _PortalValidationReasonError(
                "Invalid segmentation_backend",
                reason="invalid_segmentation_backend",
            )
        if segmentation_backend == "sam2" and sam2_model_size not in ALLOWED_SAM2_MODEL_SIZES:
            raise _PortalValidationReasonError("Invalid sam2_model_size", reason="invalid_sam2_model_size")
        if segmentation_cache not in ALLOWED_SEGMENTATION_CACHE_POLICIES:
            raise _PortalValidationReasonError("Invalid segmentation_cache", reason="invalid_segmentation_cache")
        if grouping_mode not in ALLOWED_GROUPING_MODES:
            raise _PortalValidationReasonError("Invalid grouping_mode")

        reconstruction_tier_value = ""
        if reconstruction_tier is not None and str(reconstruction_tier).strip():
            reconstruction_tier_value = str(reconstruction_tier).strip().lower()
            if reconstruction_tier_value not in ALLOWED_RECONSTRUCTION_TIERS:
                raise _PortalValidationReasonError(
                    "Invalid reconstruction_tier",
                    reason="invalid_reconstruction_tier",
                )

        raw_ingest_mode_value = ""
        if raw_ingest_mode is not None and str(raw_ingest_mode).strip():
            raw_ingest_mode_value = str(raw_ingest_mode).strip().lower()
            if raw_ingest_mode_value not in ALLOWED_RAW_INGEST_MODES:
                raise _PortalValidationReasonError("Invalid raw_ingest_mode", reason="invalid_raw_ingest_mode")

        raw_wb_mode_value = ""
        if raw_wb_mode is not None and str(raw_wb_mode).strip():
            raw_wb_mode_value = str(raw_wb_mode).strip().lower()
            if raw_wb_mode_value not in ALLOWED_RAW_WB_MODES:
                raise _PortalValidationReasonError("Invalid raw_wb_mode", reason="invalid_raw_wb_mode")

        raw_demosaic_value = ""
        if raw_demosaic is not None and str(raw_demosaic).strip():
            raw_demosaic_value = str(raw_demosaic).strip().upper()
            if not _is_valid_demosaic_name(raw_demosaic_value):
                raise _PortalValidationReasonError("Invalid raw_demosaic", reason="invalid_raw_demosaic")

        log_level_value = ""
        if log_level_raw is not None and str(log_level_raw).strip():
            log_level_value = str(log_level_raw).strip().upper()
            if log_level_value not in ALLOWED_LOG_LEVELS:
                raise _PortalValidationReasonError("Invalid log_level", reason="invalid_log_level")

        def _parse_optional_positive_int(
            value: Any,
            field_name: str,
        ) -> Optional[int]:
            if value is None or (isinstance(value, str) and not value.strip()):
                return None
            try:
                parsed = int(value)
            except (TypeError, ValueError, OverflowError):
                raise _PortalValidationReasonError(f"Invalid {field_name}") from None
            if parsed < 1:
                raise _PortalValidationReasonError(f"Invalid {field_name}")
            return parsed

        def _parse_optional_non_negative_int(
            value: Any,
            field_name: str,
        ) -> Optional[int]:
            if value is None or (isinstance(value, str) and not value.strip()):
                return None
            try:
                parsed = int(value)
            except (TypeError, ValueError, OverflowError):
                raise _PortalValidationReasonError(f"Invalid {field_name}") from None
            if parsed < 0:
                raise _PortalValidationReasonError(f"Invalid {field_name}")
            return parsed

        def _parse_optional_probability(
            value: Any,
            field_name: str,
        ) -> Optional[float]:
            if value is None or (isinstance(value, str) and not value.strip()):
                return None
            try:
                parsed = float(value)
            except (TypeError, ValueError, OverflowError):
                raise _PortalValidationReasonError(f"Invalid {field_name}") from None
            if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
                raise _PortalValidationReasonError(f"Invalid {field_name}")
            return parsed

        reconstruction_iterations = _parse_optional_positive_int(
            reconstruction_iterations_raw,
            "reconstruction_iterations",
        )
        max_workers = _parse_optional_positive_int(
            max_workers_raw,
            "max_workers",
        )
        max_gpu_workers = _parse_optional_positive_int(
            max_gpu_workers_raw,
            "max_gpu_workers",
        )
        sam2_tile_size_px = _parse_optional_positive_int(sam2_tile_size_px_raw, "sam2_tile_size_px")
        sam2_overlap_px = _parse_optional_non_negative_int(sam2_overlap_px_raw, "sam2_overlap_px")
        sam2_global_pass_longest_side = _parse_optional_positive_int(
            sam2_global_pass_longest_side_raw,
            "sam2_global_pass_longest_side",
        )
        sam2_max_concurrency = _parse_optional_positive_int(sam2_max_concurrency_raw, "sam2_max_concurrency")
        sam2_points_per_side = _parse_optional_positive_int(sam2_points_per_side_raw, "sam2_points_per_side")
        sam2_points_per_batch = _parse_optional_positive_int(sam2_points_per_batch_raw, "sam2_points_per_batch")
        sam2_pred_iou_thresh = _parse_optional_probability(sam2_pred_iou_thresh_raw, "sam2_pred_iou_thresh")
        sam2_stability_score_thresh = _parse_optional_probability(
            sam2_stability_score_thresh_raw,
            "sam2_stability_score_thresh",
        )
        sam2_crop_n_layers = _parse_optional_non_negative_int(sam2_crop_n_layers_raw, "sam2_crop_n_layers")
        if sam2_tile_size_px is not None and sam2_overlap_px is not None and sam2_overlap_px >= sam2_tile_size_px:
            raise _PortalValidationReasonError("Invalid sam2_overlap_px")

        sam2_checkpoint_path = ""
        if sam2_checkpoint_path_raw is not None and str(sam2_checkpoint_path_raw).strip():
            if segmentation_backend == "sam2":
                validation = _resolve_managed_sam2_checkpoint_validation(str(sam2_checkpoint_path_raw))
                if validation.reason is not None:
                    raise _PortalValidationReasonError(
                        _managed_sam2_reason_message(validation.reason),
                        reason=validation.reason,
                    )
                sam2_checkpoint_path = str(validation.normalized_path or "")
            else:
                sam2_checkpoint_path = _validate_path_against_roots(
                    str(sam2_checkpoint_path_raw),
                    ALLOWED_INPUT_ROOTS,
                )

        cameras_sidecar_path = ""
        if cameras_sidecar_path_raw is not None and str(cameras_sidecar_path_raw).strip():
            cameras_sidecar_path = _validate_path_against_roots(
                str(cameras_sidecar_path_raw),
                ALLOWED_INPUT_ROOTS,
            )

        enable_materials_v3 = _as_bool(_pick(args, "materials_v3", "materials", default=False))
        argv.extend(
            [
                "--preset",
                preset,
                "--quality-tier",
                quality,
                "--depth-backend",
                backend,
                "--enable-segmentation",
                onoff(enable_segmentation),
                "--segmentation-backend",
                segmentation_backend,
                "--segmentation-cache",
                segmentation_cache,
                "--materials-v3",
                onoff(enable_materials_v3),
                "--pbr",
                onoff(_pick(args, "pbr", default=False)),
                "--save-float-depth",
                onoff(save_float_depth),
                "--cache-depth",
                onoff(
                    _pick(
                        args,
                        "cache_depth",
                        "cacheDepth",
                        default=False,
                    )
                ),
            ]
        )
        if segmentation_backend == "sam2":
            argv.extend(["--sam2-model-size", sam2_model_size])
        if segmentation_backend == "sam2" and sam2_checkpoint_path:
            argv.extend(["--sam2-checkpoint-path", sam2_checkpoint_path])
        if segmentation_backend == "sam2" and _as_bool(sam2_tiling_enabled, default=False):
            argv.append("--sam2-tiling-enabled")
        if segmentation_backend == "sam2" and sam2_tile_size_px is not None:
            argv.extend(["--sam2-tile-size-px", str(sam2_tile_size_px)])
        if segmentation_backend == "sam2" and sam2_overlap_px is not None:
            argv.extend(["--sam2-overlap-px", str(sam2_overlap_px)])
        if segmentation_backend == "sam2" and sam2_global_pass_longest_side is not None:
            argv.extend(["--sam2-global-pass-longest-side", str(sam2_global_pass_longest_side)])
        if segmentation_backend == "sam2" and sam2_max_concurrency is not None:
            argv.extend(["--sam2-max-concurrency", str(sam2_max_concurrency)])
        if segmentation_backend == "sam2" and sam2_points_per_side is not None:
            argv.extend(["--sam2-points-per-side", str(sam2_points_per_side)])
        if segmentation_backend == "sam2" and sam2_points_per_batch is not None:
            argv.extend(["--sam2-points-per-batch", str(sam2_points_per_batch)])
        if segmentation_backend == "sam2" and sam2_pred_iou_thresh is not None:
            argv.extend(["--sam2-pred-iou-thresh", str(sam2_pred_iou_thresh)])
        if segmentation_backend == "sam2" and sam2_stability_score_thresh is not None:
            argv.extend(["--sam2-stability-score-thresh", str(sam2_stability_score_thresh)])
        if segmentation_backend == "sam2" and sam2_crop_n_layers is not None:
            argv.extend(["--sam2-crop-n-layers", str(sam2_crop_n_layers)])
        if _as_bool(strict_segmentation, default=False):
            argv.append("--strict-segmentation")

        if depth_device:
            argv.extend(["--depth-device", str(depth_device)])
        if backend == "da3":
            argv.extend(["--model-key", model_key])

        argv.extend(
            [
                "--output-bit-depth",
                str(_pick(args, "output_bit_depth", "outputBitDepth", default=16)),
                "--emit-run-card",
                onoff(
                    _pick(
                        args,
                        "emit_run_card",
                        "emitRunCard",
                        default=True,
                    )
                ),
                "--run-card-version",
                str(
                    _pick(
                        args,
                        "run_card_version",
                        "runCardVersion",
                        default="v1",
                    )
                    or "v1"
                )
                .strip()
                .lower(),
                "--run-card-include-proofs",
                onoff(
                    _pick(
                        args,
                        "run_card_include_proofs",
                        "runCardIncludeProofs",
                        default=False,
                    )
                ),
            ]
        )

        enable_v2_value = _pick(args, "enable_v2", "enableV2")
        enable_v2_specified = enable_v2_value is not None
        enable_v2 = _as_bool(enable_v2_value, default=True)
        if enable_v2_specified:
            argv.extend(["--enable-v2", onoff(enable_v2)])
        if enable_v2:
            v2_preset = _pick(args, "v2_preset", "v2Preset")
            if v2_preset:
                argv.extend(["--v2-preset", str(v2_preset)])
        if enable_materials_v3 or enable_v2:
            v2_input_color = _pick(args, "v2_input_color", "v2InputColor", default="auto")
            if not isinstance(v2_input_color, str) or v2_input_color not in {
                "auto",
                "auto_assume_srgb",
                "srgb",
                "linear_srgb",
            }:
                raise HTTPException(status_code=400, detail="Unsupported V2 input color policy")
            argv.extend(["--v2-input-color", v2_input_color])

        if _as_bool(
            _pick(
                args,
                "non_commercial_ok",
                "nonCommercialOk",
                default=False,
            )
        ):
            argv.extend(["--non-commercial-ok", "true"])
        if _as_bool(
            _pick(
                args,
                "accept_apple_depth_pro_research_license",
                "acceptAppleDepthProResearchLicense",
                default=False,
            )
        ):
            argv.extend(
                [
                    "--accept-apple-depth-pro-research-license",
                    "true",
                ]
            )
        if _as_bool(
            _pick(
                args,
                "accept_research_tools_license",
                "acceptResearchToolsLicense",
                default=False,
            )
        ):
            argv.extend(["--accept-research-tools-license", "true"])

        vlm_captioning_enabled = _as_bool(
            _pick(args, "vlm_captioning_enabled", "vlmCaptioningEnabled", default=False),
            default=False,
        )
        if vlm_captioning_enabled:
            vlm_captioning_backend = (
                str(
                    _pick(
                        args,
                        "vlm_captioning_backend",
                        "vlmCaptioningBackend",
                        default="fastvlm",
                    )
                    or "fastvlm"
                )
                .strip()
                .lower()
            )
            if vlm_captioning_backend not in ALLOWED_VLM_CAPTIONING_BACKENDS:
                raise _PortalValidationReasonError(
                    "Invalid vlm_captioning_backend",
                    reason="invalid_vlm_captioning_backend",
                )
            vlm_captioning_model = (
                str(
                    _pick(
                        args,
                        "vlm_captioning_model",
                        "vlmCaptioningModel",
                        default="default",
                    )
                    or "default"
                ).strip()
                or "default"
            )
            vlm_captioning_proxy_format = (
                str(
                    _pick(
                        args,
                        "vlm_captioning_proxy_format",
                        "vlmCaptioningProxyFormat",
                        default="png",
                    )
                    or "png"
                )
                .strip()
                .lower()
            )
            if vlm_captioning_proxy_format not in ALLOWED_VLM_CAPTIONING_PROXY_FORMATS:
                raise _PortalValidationReasonError(
                    "Invalid vlm_captioning_proxy_format",
                    reason="invalid_vlm_captioning_proxy_format",
                )
            vlm_captioning_max_side_px = (
                _parse_optional_positive_int(
                    _pick(
                        args,
                        "vlm_captioning_max_side_px",
                        "vlmCaptioningMaxSidePx",
                        default=1600,
                    ),
                    "vlm_captioning_max_side_px",
                )
                or 1600
            )
            fastvlm_timeout_seconds = (
                _parse_optional_positive_int(
                    _pick(
                        args,
                        "fastvlm_timeout_seconds",
                        "fastvlmTimeoutSeconds",
                        default=180,
                    ),
                    "fastvlm_timeout_seconds",
                )
                or 180
            )
            argv.extend(
                [
                    "--vlm-captioning",
                    "on",
                    "--vlm-captioning-backend",
                    vlm_captioning_backend,
                    "--vlm-captioning-model",
                    vlm_captioning_model,
                    "--vlm-captioning-proxy-format",
                    vlm_captioning_proxy_format,
                    "--vlm-captioning-max-side-px",
                    str(vlm_captioning_max_side_px),
                    "--fastvlm-timeout-seconds",
                    str(fastvlm_timeout_seconds),
                ]
            )
            fastvlm_python = str(
                _pick(
                    args,
                    "fastvlm_python_executable",
                    "fastvlmPythonExecutable",
                    default="",
                )
                or ""
            ).strip()
            if fastvlm_python:
                argv.extend(["--fastvlm-python", fastvlm_python])
            fastvlm_mlx_vlm_dir = str(
                _pick(
                    args,
                    "fastvlm_mlx_vlm_dir",
                    "fastvlmMlxVlmDir",
                    default="",
                )
                or ""
            ).strip()
            if fastvlm_mlx_vlm_dir:
                argv.extend(["--fastvlm-mlx-vlm-dir", fastvlm_mlx_vlm_dir])

        argv.extend(
            [
                "--enable-reconstruction",
                onoff(enable_reconstruction),
            ]
        )
        argv.extend(["--grouping-mode", grouping_mode])
        if cameras_sidecar_path:
            argv.extend(["--cameras-sidecar-path", cameras_sidecar_path])
        if reconstruction_iterations is not None:
            argv.extend(
                [
                    "--reconstruction-iterations",
                    str(reconstruction_iterations),
                ]
            )
        if reconstruction_tier_value:
            argv.extend(
                [
                    "--reconstruction-tier",
                    reconstruction_tier_value,
                ]
            )
        argv.extend(
            [
                "--emit-scene-debug-bundle",
                onoff(emit_scene_debug_bundle),
            ]
        )

        if _as_bool(
            _pick(
                args,
                "force_depth",
                "forceDepth",
                default=False,
            )
        ):
            argv.append("--force-depth")
        if _as_bool(
            _pick(
                args,
                "strict_inputs",
                "strictInputs",
                default=False,
            )
        ):
            argv.append("--strict-inputs")
        if _as_bool(
            _pick(
                args,
                "verify_images",
                "verifyImages",
                default=False,
            )
        ):
            argv.append("--verify-images")
        if _as_bool(
            _pick(
                args,
                "allow_semantic_fallback",
                "allowSemanticFallback",
                default=False,
            )
        ):
            argv.append("--allow-semantic-fallback")

        if raw_ingest_mode_value:
            argv.extend(["--raw-ingest-mode", raw_ingest_mode_value])
        if raw_wb_mode_value:
            argv.extend(["--raw-wb-mode", raw_wb_mode_value])
        if raw_demosaic_value:
            argv.extend(["--raw-demosaic", raw_demosaic_value])

        if max_workers is not None:
            argv.extend(["--max-workers", str(max_workers)])
        if max_gpu_workers is not None:
            argv.extend(["--max-gpu-workers", str(max_gpu_workers)])

        verbose_enabled = _as_bool(_pick(args, "verbose", default=False))
        quiet_enabled = _as_bool(_pick(args, "quiet", default=False))
        if verbose_enabled and quiet_enabled:
            print(
                "Error: --verbose and --quiet cannot both be enabled.\n"
                "Use --verbose for detailed output"
                " or --quiet for minimal output.",
                file=sys.stderr,
            )
            raise _PortalValidationReasonError(
                "verbose and quiet are mutually exclusive",
                reason="conflicting_log_verbosity_flags",
            )
        if verbose_enabled:
            argv.append("--verbose")
        if quiet_enabled:
            argv.append("--quiet")
        if log_level_value:
            argv.extend(["--log-level", log_level_value])
    elif pipeline in ARCHIVE_GATE_PIPELINES:
        argv = _archive_gate_argv(
            str(pipeline),
            args,
            input_dir,
            output_dir,
        )

    return argv


@asynccontextmanager
async def _orchestrator_lifespan(app: "FastAPI") -> "AsyncGenerator[None, None]":
    if _uses_dispatch_authority():
        if os.getenv("TP_ORCHESTRATOR_STATE_BACKEND", "memory").strip().lower() != "postgres":
            raise RuntimeError("Redis locator dispatch requires the Postgres state backend")
        if PILOT_MAX_ACTIVE_JOBS_PER_TENANT <= 0:
            raise RuntimeError("Redis locator dispatch requires TP_PILOT_MAX_ACTIVE_JOBS_PER_TENANT > 0")
        if WORKER_HEARTBEAT_INTERVAL_SECONDS >= WORKER_LEASE_SECONDS:
            raise RuntimeError("worker heartbeat interval must be shorter than its lease")
        await get_operational_record_store().validate_cutover()
    if _job_api_key_enforced() and not API_KEY_SECRET:
        LOGGER.warning(
            "TP_ENFORCE_JOB_API_KEY is enabled but"
            " TP_API_KEY is unset; protected /v1 endpoints"
            " will return AUTH_CONFIGURATION_ERROR."
        )

    # Phase 1.C restart recovery: at process startup the runtime registry
    # is empty by construction, so any job the repository still records as
    # queued/running is necessarily orphaned by a previous process. Mark
    # them failed with worker_lost_on_restart so SSE late-clients see a
    # terminal done event instead of hanging on a dead state.
    #
    # Memory backend (default): the repository is per-process so there are
    # no orphans and the sweep is a deterministic no-op.
    # Postgres backend (TP_ORCHESTRATOR_STATE_BACKEND=postgres): the sweep
    # does the real work.
    #
    # Cache the repository on app.state so startup and shutdown share the
    # same instance: avoids double construction and prevents a confusing
    # "config error during shutdown" if TP_DATABASE_URL was misconfigured
    # at boot - the misconfig surfaces once at startup and shutdown is a
    # quiet no-op rather than a second loud failure.
    try:
        repo = get_job_repository()
    except Exception:  # noqa: BLE001 - never block startup on recovery
        LOGGER.exception("orchestrator repository construction failed; skipping restart recovery")
        repo = None
        app.state.job_repository_unavailable = True
    else:
        app.state.job_repository_unavailable = False
    app.state.job_repository = repo

    if repo is None or _uses_dispatch_authority():
        # Other hosts may hold live claims; only DB-clock expiry can recover them.
        app.state.restart_recovery_swept = []
    else:
        try:
            swept = await sweep_orphaned_jobs(repo)
            app.state.restart_recovery_swept = list(swept)
        except Exception:  # noqa: BLE001 - never block startup on recovery
            LOGGER.exception("orchestrator restart recovery sweep failed; continuing startup")
            app.state.restart_recovery_swept = []

    existing_task = getattr(app.state, "cleanup_task", None)
    if existing_task is None or existing_task.done():
        app.state.cleanup_task = asyncio.create_task(_cleanup_loop())

    # Broker-mediated dispatch substrate (Phases 2.A–2.E). Always-on
    # since Phase 2.E removed the in-band fallback. Each worker task
    # consumes one job at a time; the pool size mirrors
    # ``MAX_CONCURRENT_JOBS`` so the broker matches the orchestrator's
    # admission concurrency cap. Broker construction failures are
    # logged and the worker pool is left disabled — the orchestrator
    # still serves HTTP, and ``_dispatch_job`` will fail-close with a
    # 503 on every admission until the broker is recoverable, which
    # is the right blast radius for a misconfigured deployment.
    app.state.worker_stop_event = None
    app.state.worker_tasks = []
    app.state.queue_broker = None
    app.state.reclaim_sweep_task = None
    try:
        broker = get_queue_broker()
    except Exception:  # noqa: BLE001 - never block startup on broker
        LOGGER.exception("queue broker unavailable; in-process worker pool disabled")
        broker = None
    if broker is not None:
        app.state.queue_broker = broker
        stop_event = asyncio.Event()
        pending_legacy_reclaims: Dict[str, Optional[JobRecord]] = {}
        app.state.worker_stop_event = stop_event
        if ORCHESTRATOR_IN_PROCESS_WORKERS_ENABLED:
            for slot in range(MAX_CONCURRENT_JOBS):
                worker_config = WorkerConfig(
                    worker_id=f"inproc-{uuid.uuid4().hex}-{slot}",
                    lease_seconds=WORKER_LEASE_SECONDS,
                    heartbeat_interval_seconds=WORKER_HEARTBEAT_INTERVAL_SECONDS,
                    poll_interval_seconds=WORKER_POLL_INTERVAL_SECONDS,
                )
                app.state.worker_tasks.append(
                    asyncio.create_task(
                        run_worker_forever(
                            broker=broker,
                            config=worker_config,
                            executor=partial(_orchestrator_job_executor, pending_legacy_reclaims=pending_legacy_reclaims),
                            stop_event=stop_event,
                        )
                    )
                )
        else:
            LOGGER.info("in-process worker pool disabled; expecting external orchestrator worker process")
        # Phase 2.D — periodic broker-reclaim reconciler. Shares
        # ``stop_event`` with the worker pool so a single signal
        # winds down the whole broker-dispatch substrate.
        app.state.reclaim_sweep_task = asyncio.create_task(
            _reclaim_sweep_loop(broker, repo, stop_event, pending_legacy_reclaims=pending_legacy_reclaims)
        )
    try:
        yield
    finally:
        worker_stop_event = getattr(app.state, "worker_stop_event", None)
        worker_tasks = getattr(app.state, "worker_tasks", []) or []
        reclaim_sweep_task = getattr(app.state, "reclaim_sweep_task", None)
        if worker_stop_event is not None:
            worker_stop_event.set()
        # The reclaim sweep observes the same stop_event the worker pool
        # uses; awaiting it here is bounded by the timeout below.
        if reclaim_sweep_task is not None:
            try:
                await asyncio.wait_for(reclaim_sweep_task, timeout=WORKER_SHUTDOWN_GRACE_SECONDS)
            except asyncio.TimeoutError:
                reclaim_sweep_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await reclaim_sweep_task
            except Exception:  # noqa: BLE001 - sweep loop failure must not block shutdown
                LOGGER.exception("reclaim sweep task raised during shutdown")
            app.state.reclaim_sweep_task = None
        if worker_tasks:
            # ``run_worker_forever`` only checks ``stop_event`` between
            # jobs, so a long-running executor would otherwise block
            # shutdown indefinitely. Give the pool a bounded grace
            # period to wind down cleanly, then escalate to
            # ``task.cancel()`` so the lifespan can complete and the
            # broker / repository close paths still run. ``gather`` with
            # ``return_exceptions=True`` so one worker failure cannot
            # mask the others or prevent the subsequent cleanup.
            try:
                await asyncio.wait_for(
                    asyncio.gather(*worker_tasks, return_exceptions=True),
                    timeout=WORKER_SHUTDOWN_GRACE_SECONDS,
                )
            except asyncio.TimeoutError:
                LOGGER.warning(
                    "worker pool did not stop within %.1fs; cancelling %d task(s)",
                    WORKER_SHUTDOWN_GRACE_SECONDS,
                    sum(1 for t in worker_tasks if not t.done()),
                )
                for task in worker_tasks:
                    if not task.done():
                        task.cancel()
                results = await asyncio.gather(*worker_tasks, return_exceptions=True)
                for task, result in zip(worker_tasks, results):
                    if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                        LOGGER.exception("worker task %r raised during shutdown", task, exc_info=result)
            else:
                # Even within the grace period, a worker may have raised
                # before stop_event observed; surface it for ops.
                for task in worker_tasks:
                    if task.done() and not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            LOGGER.exception("worker task %r raised during shutdown", task, exc_info=exc)
        app.state.worker_stop_event = None
        app.state.worker_tasks = []
        queue_broker = getattr(app.state, "queue_broker", None)
        if queue_broker is not None:
            try:
                await queue_broker.close()
            except Exception:  # noqa: BLE001 - never block shutdown on close
                LOGGER.exception("queue broker close failed")
        app.state.queue_broker = None
        cleanup_task = getattr(app.state, "cleanup_task", None)
        if cleanup_task is not None:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            app.state.cleanup_task = None
        # Best-effort dispose of the repository's connection pool. The
        # memory backend's close() is a no-op; the Postgres backend
        # disposes its shared AsyncEngine. Reuse the repository instance
        # cached at startup so a startup-time construction failure isn't
        # re-emitted at shutdown.
        repo_for_close = getattr(app.state, "job_repository", None)
        if repo_for_close is not None:
            try:
                await repo_for_close.close()
            except Exception:  # noqa: BLE001 - never block shutdown on close
                LOGGER.exception("orchestrator repository close failed")
        app.state.job_repository = None
        app.state.job_repository_unavailable = False


class _PhotographicReviewApplication(FastAPI):
    """Keep native resource ownership outside all ASGI buffering/error layers."""

    def build_middleware_stack(self) -> Any:
        from transformation_portal.orchestrator.photographic_review_service import PhotographicTransportMiddleware

        return PhotographicTransportMiddleware(super().build_middleware_stack())


app = _PhotographicReviewApplication(
    title="Transformation Portal Orchestrator",
    version="0.3.0",
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
    lifespan=_orchestrator_lifespan,
)
app.state.cleanup_task = None
app.state.job_repository = None
app.state.job_repository_unavailable = False

if ENABLE_API_DOCS:
    app.include_router(create_api_docs_router(app))

if ENABLE_TRUSTED_HOSTS:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=TRUSTED_HOSTS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Accept",
        "Authorization",
        API_KEY_HEADER,
        PILOT_TENANT_HEADER,
    ],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    if not _is_versioned_api_path(request.url.path):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

    path = request.url.path
    status_code = exc.status_code
    headers = exc.headers
    raw_detail = exc.detail
    message = _public_http_error_message(status_code, path)
    if isinstance(raw_detail, str) and raw_detail.strip():
        LOGGER.warning(
            "Sanitized HTTPException detail for %s %s (%s)",
            request.method,
            path,
            status_code,
        )
    del exc
    return _error_response(
        status_code,
        code=_http_status_error_code(status_code),
        message=message,
        details={"path": path},
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    if not _is_versioned_api_path(request.url.path):
        return await fastapi_request_validation_exception_handler(
            request,
            exc,
        )
    path = request.url.path
    del exc
    return _error_response(
        400,
        code="INVALID_ARGUMENT",
        message="request validation failed",
        details={
            "path": path,
            "reason": "request_validation_failed",
        },
    )


@app.middleware("http")
async def security_layer(
    request: Request,
    call_next: Callable[[Request], Any],
) -> Response:
    should_echo_traceparent = request.url.path == "/portal/bootstrap" or _is_versioned_api_path(request.url.path)
    if should_echo_traceparent:
        _portal_request_trace_context(request)

    maybe_error = _enforce_content_length_limit(request)
    if maybe_error is not None:
        if should_echo_traceparent:
            maybe_error.headers.setdefault("traceparent", request.state.trace_context.traceparent)
        return maybe_error

    _install_stream_body_limit(request)

    # Throttle before authenticating: failed API-key attempts must consume the
    # per-client budget, otherwise key guessing is never rate limited.
    client_ip = _extract_client_ip(request)
    rate_decision = _is_rate_limited(client_ip, _now())
    if rate_decision.limited:
        rate_headers = _rate_limit_response_headers(
            limit=RATE_LIMIT_PER_MINUTE,
            remaining=0,
            retry_after=rate_decision.retry_after_seconds,
            reset_epoch=rate_decision.reset_epoch_seconds,
        )
        response = _error_response(
            429,
            code="RATE_LIMITED",
            message="rate limit exceeded",
            details={"client_ip": client_ip},
            headers=rate_headers,
        )
        if should_echo_traceparent:
            response.headers.setdefault("traceparent", request.state.trace_context.traceparent)
        return response

    requires_configured_key = request.url.path.rstrip("/") == PORTAL_OUTPUT_DIRECTORY_ROUTE
    if _is_protected_api_key_endpoint(request.url.path) and (_job_api_key_enforced() or requires_configured_key):
        if not API_KEY_SECRET:
            response = _error_response(
                503,
                code="AUTH_CONFIGURATION_ERROR",
                message=("protected endpoint authentication is" " enforced but TP_API_KEY is not" " configured"),
                details={"path": request.url.path, "env": "TP_API_KEY"},
            )
            if should_echo_traceparent:
                response.headers.setdefault("traceparent", request.state.trace_context.traceparent)
            return response
        if not _has_valid_api_key(request):
            response = _error_response(
                401,
                code="UNAUTHORIZED",
                message="invalid or missing API key",
                details={"path": request.url.path},
            )
            if should_echo_traceparent:
                response.headers.setdefault("traceparent", request.state.trace_context.traceparent)
            return response

    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if _is_versioned_api_path(request.url.path):
        response.headers.setdefault("Cache-Control", "no-store")
    if should_echo_traceparent:
        response.headers.setdefault("traceparent", request.state.trace_context.traceparent)
    return response


def _portal_html_response() -> Response:
    if not PORTAL_HTML.exists():
        raise HTTPException(
            status_code=500,
            detail="portal.html is missing",
        )
    bundle = _get_portal_asset_bundle()
    return Response(
        content=bundle.html_bytes,
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "Content-Type": "text/html; charset=utf-8",
        },
    )


@app.get("/")
async def serve_ui(request: Request) -> Response:
    # Preserve the original query string so legacy/deep links such as
    # ``/?view=review`` continue to land on the correct workspace tab after
    # the redirect to the canonical ``/portal`` route.
    query = request.url.query
    target = "/portal"
    if query:
        target = f"{target}?{query}"
    return RedirectResponse(
        url=target,
        status_code=307,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/portal")
async def serve_portal() -> Response:
    """Serves the single-file portal UI at its canonical route."""
    return _portal_html_response()


@app.get("/portal/assets/{asset_path:path}")
async def serve_portal_asset(asset_path: str, request: Request) -> Response:
    try:
        resolved_asset = _resolve_portal_asset(asset_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="portal asset not found") from exc

    requested_fingerprint = _requested_portal_asset_fingerprint(request)
    if asset_path == "portal.css":
        css_asset = _get_portal_css_asset()
        cache_control = _portal_asset_cache_control(css_asset.fingerprint, requested_fingerprint)
        etag = _portal_asset_etag(css_asset.fingerprint)
        if _portal_asset_request_etag_matches(request, etag):
            return _portal_asset_not_modified_response(etag=etag, cache_control=cache_control)
        return Response(
            content=css_asset.content_bytes,
            headers={
                "Cache-Control": cache_control,
                "Content-Type": resolved_asset.media_type,
                "ETag": etag,
            },
        )

    direct_fingerprint = _get_portal_direct_asset_fingerprint(asset_path)
    cache_control = _portal_asset_cache_control(direct_fingerprint, requested_fingerprint)
    etag = _portal_asset_etag(direct_fingerprint)
    if _portal_asset_request_etag_matches(request, etag):
        return _portal_asset_not_modified_response(etag=etag, cache_control=cache_control)
    return FileResponse(
        str(resolved_asset.path),
        media_type=resolved_asset.media_type,
        headers={
            "Cache-Control": cache_control,
            "ETag": etag,
        },
    )


@app.get(f"/portal/video/{PORTAL_VIDEO_ASSET_NAME}")
async def serve_portal_video() -> Response:
    if not PORTAL_VIDEO_PATH.is_file():
        return _error_response(
            404,
            code="NOT_FOUND",
            message="portal video asset not found",
        )

    return FileResponse(
        str(PORTAL_VIDEO_PATH),
        media_type=_artifact_content_type(PORTAL_VIDEO_PATH),
        headers={"Cache-Control": PORTAL_VIDEO_CACHE_CONTROL},
    )


@app.get(f"/v1/portal/video/{PORTAL_VIDEO_ASSET_NAME}")
async def redirect_legacy_portal_video() -> Response:
    return RedirectResponse(
        url=f"/portal/video/{PORTAL_VIDEO_ASSET_NAME}",
        status_code=307,
        headers={"Cache-Control": "no-store"},
    )


@app.get("/portal/bootstrap")
async def portal_bootstrap(request: Request) -> JSONResponse:
    """Expose standalone portal auth mode for direct backend debugging."""
    actor = _portal_actor_from_request(request)
    recovery_context = None
    submission_receipts = False
    catalogue_thumbnails = False
    if PILOT_CONTROL_PLANE_ENABLED:
        try:
            tenant, denied = await _pilot_tenant_from_request(request, action="recovery_context", materialize=False)
            if denied is None and tenant is not None:
                verified = _verified_frontdoor_actor(request)
                recovery_context = {
                    "schema": "tp.portal.recovery_context.v1",
                    "tenantId": tenant.tenant_id,
                    "ownerId": verified_actor_owner(tenant.tenant_id, verified),
                }
                if _job_submission_writes_enabled():
                    # The column read also establishes migration/provider readiness.
                    await get_operational_record_store().submission_receipt(
                        tenant.tenant_id, submission_owner(tenant.tenant_id, verified), "capability-probe"
                    )
                    submission_receipts = True
                if (
                    _env_bool("TP_PHOTO_REVIEW_ENABLED", False)
                    and os.getenv("TP_PHOTO_REVIEW_THUMBNAILS_ENABLED", "0").strip() == "1"
                ):
                    from transformation_portal.orchestrator.photographic_review_store import get_review_store

                    # Establish the actual projection provider/schema, without
                    # reading job artifacts or creating a review projection.
                    await get_review_store().get("thumbnail-capability-probe", tenant.tenant_id)
                    catalogue_thumbnails = True
        except Exception:  # noqa: BLE001 - preserve bootstrap, fail closed for new capability
            LOGGER.warning("durable recovery bootstrap context unavailable", exc_info=True)
    return JSONResponse(
        {
            "authMode": _auth_mode(),
            "csrfToken": None,
            "actor": None,
            "recoveryContext": recovery_context,
            "features": {
                "apiKeyInput": True,
                "directDebug": True,
                "artifactViewerModal": _portal_artifact_viewer_modal_enabled(None),
                "reviewSurfaceDeferred": _portal_review_surface_deferred_enabled(None),
                "stagedUploads": _portal_staged_uploads_enabled(None),
                "uploadReceipts": await _portal_upload_receipts_capability(request),
                "rumTelemetry": _portal_rum_enabled(None),
                "fastVlmCaptioning": _portal_fastvlm_captioning_enabled(actor),
                "photographicDeliveryHistory": os.getenv("TP_PHOTO_REVIEW_HISTORY_UI_ENABLED", "0").strip() == "1",
                "photographicRecordedPresentation": os.getenv("TP_PHOTO_REVIEW_RECORDED_UI_ENABLED", "0").strip() == "1",
                "photographicPagedCatalogue": os.getenv("TP_PHOTO_REVIEW_PAGED_UI_ENABLED", "0").strip() == "1",
                "jobSubmissionReceipts": submission_receipts,
                "photographicCatalogueThumbnails": catalogue_thumbnails,
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/healthz", response_model=HealthzResponse)
async def healthz() -> JSONResponse:
    """Lightweight health check endpoint for managed front door and load balancers.

    Returns a minimal status response without verbose details, suitable for
    Kubernetes probes, external health monitors, and managed authentication flows.
    This endpoint is referenced by the portal UI when in managed auth mode or
    before bootstrap is ready.
    """
    return JSONResponse(
        {"ok": True, "time": _now()},
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


@app.get(
    "/ready",
    response_model=ReadyResponse,
    # Preserve current wire shape: when TP_READY_VERBOSE=false, the handler
    # returns a dict WITHOUT the cli/jobs/security keys. Without this flag,
    # FastAPI would fill in those Optional fields as null and emit them,
    # which is a wire-format change external probes shouldn't see.
    response_model_exclude_none=True,
)
async def ready() -> Dict[str, Any]:
    identity_configured = True
    if PILOT_CONTROL_PLANE_ENABLED:
        try:
            _pilot_identity_memberships()
        except IdentityConfigurationError:
            identity_configured = False
    artifact_store = await _artifact_store_readiness()
    response: Dict[str, Any] = {
        "ok": bool(artifact_store.get("configured")) and identity_configured,
        "time": _now(),
        "version": APP_VERSION,
        "artifact_store": artifact_store,
    }
    if READY_VERBOSE:
        try:
            _, total_jobs = await _job_repository().list(limit=1)
            active_jobs = await _active_job_count()
            jobs_block: Dict[str, Any] = {"active": active_jobs, "total": total_jobs}
        except Exception:  # noqa: BLE001 - verbose readiness should stay redacted
            jobs_block = {"active": None, "total": None, "repository_unavailable": True}
        response["cli"] = {
            "lux-depth-v3": _lux_depth_runner_available(),
            "archive-governance": ARCHIVE_GOVERNANCE_SCRIPT.is_file(),
            "python": sys.version.split()[0],
        }
        response["jobs"] = jobs_block
        response["security"] = {
            "api_key_enforced_for_jobs": _job_api_key_enforced(),
            "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
            "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "trusted_hosts_enabled": ENABLE_TRUSTED_HOSTS,
            "trust_x_forwarded_for": TRUST_X_FORWARDED_FOR,
            "trusted_proxy_ips_count": len(TRUSTED_PROXY_IPS),
            "allowed_input_roots_count": len(ALLOWED_INPUT_ROOTS),
            "allowed_output_roots_count": len(ALLOWED_OUTPUT_ROOTS),
            "allow_sse_query_api_key": ALLOW_SSE_QUERY_API_KEY,
            "docs_enabled": ENABLE_API_DOCS,
        }
    return response


@app.get("/v1/readiness", response_model=ReadinessEnvelope)
async def readiness(request: Request) -> JSONResponse:
    if PILOT_CONTROL_PLANE_ENABLED:
        try:
            _pilot_identity_memberships()
        except IdentityConfigurationError:
            return _pilot_identity_configuration_error()
    has_api_key = _has_valid_api_key(request)
    storage_issue = _execution_storage_readiness_issue() if has_api_key and _uses_dispatch_authority() else None
    pipeline_data: Dict[str, Any] = {}
    for pipeline_name in (
        "lux-depth-v3",
        "lux-depth",
        "lux-depth-v5",
        "lux-depth-v6",
        "archive-gate-a",
        "archive-gate-b",
        "archive-gate-c",
    ):
        pipeline_readiness = _evaluate_pipeline_readiness(pipeline_name)
        if storage_issue is not None:
            pipeline_readiness = _with_readiness_blocker(pipeline_readiness, storage_issue)
        pipeline_data[pipeline_name] = pipeline_readiness
    if not has_api_key:
        # The route is public; interpreter, script and runtime paths are for
        # authenticated operators only.
        pipeline_data = redact_pipeline_readiness_host_details(pipeline_data)

    audit_response = await _record_pilot_audit(
        action="readiness",
        decision="accepted",
        request=request,
        details={"pipelines": sorted(pipeline_data)},
    )
    if audit_response is not None:
        return audit_response

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.readiness.v1",
            success=True,
            data={
                "server": {
                    "time": _now(),
                    "version": APP_VERSION,
                    "auth_mode": _auth_mode(),
                    "backend_live": True,
                },
                "pipelines": pipeline_data,
            },
            error=None,
        )
    )


@app.get("/v1/presets", response_model=PresetsEnvelope)
async def list_presets(pipeline: Optional[str] = None) -> JSONResponse:
    if pipeline is not None and pipeline not in PRESET_CATALOG:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message=f"Unsupported pipeline '{pipeline}'",
            details={
                "field": "pipeline",
                "allowed": sorted(PRESET_CATALOG.keys()),
            },
        )

    data: Dict[str, Any]
    if pipeline is None:
        data = {
            "pipelines": [
                {
                    "pipeline": pipeline_name,
                    "presets": presets,
                }
                for pipeline_name, presets in PRESET_CATALOG.items()
            ],
        }
    else:
        data = {
            "pipeline": pipeline,
            "presets": PRESET_CATALOG[pipeline],
        }

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.presets.v1",
            success=True,
            data=data,
            error=None,
        )
    )


@app.get("/v1/config-metadata", response_model=ConfigMetadataEnvelope)
async def config_metadata(pipeline: str) -> JSONResponse:
    pipeline_name = str(pipeline or "").strip()
    if pipeline_name == "lux-depth":
        from transformation_portal.portal.lux_depth_jobs import lux_depth_config_metadata

        metadata = lux_depth_config_metadata()
    elif pipeline_name == "lux-depth-v3":
        metadata = _lux_config_metadata()
    else:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="unsupported config metadata pipeline",
            details={"field": "pipeline", "allowed": ["lux-depth-v3", "lux-depth"]},
        )

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.config_metadata.v1",
            success=True,
            data=metadata,
            error=None,
        )
    )


@app.post("/v1/config-preview", response_model=ConfigPreviewEnvelope)
async def config_preview(request: Request, payload: Dict[str, Any]) -> JSONResponse:
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="config_preview")
    if tenant_error is not None:
        return tenant_error
    path_error = await _pilot_enforce_request_paths(tenant, payload, action="config_preview", request=request)
    if path_error is not None:
        return path_error
    try:
        preview = await _build_config_preview_threaded(
            payload,
            portal_actor=_portal_actor_from_request(request),
            tenant=tenant,
        )
    except ValueError:
        audit_response = await _record_pilot_audit(
            action="config_preview",
            decision="rejected",
            tenant_id=tenant.tenant_id if tenant is not None else None,
            request=request,
            details={"reason": "unsupported_pipeline"},
        )
        if audit_response is not None:
            return audit_response
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="invalid config preview request",
            details={"field": "payload", "reason": "unsupported_pipeline"},
        )

    pipeline = str(preview.get("pipeline") or payload.get("pipeline") or "").strip()
    pipeline_error = await _pilot_enforce_pipeline(
        tenant,
        pipeline=pipeline,
        action="config_preview",
        request=request,
    )
    if pipeline_error is not None:
        return pipeline_error
    storage_issue = (
        _execution_storage_readiness_issue() if _uses_dispatch_authority() and _has_valid_api_key(request) else None
    )
    if storage_issue is not None:
        preview["readiness"] = _with_readiness_blocker(preview["readiness"], storage_issue)
        preview["next_best_action"] = _preview_next_best_action(
            pipeline=pipeline,
            errors=preview["field_errors"],
            warnings=preview["field_warnings"],
            readiness_snapshot=preview["readiness"],
        )
    audit_response = await _record_pilot_audit(
        action="config_preview",
        decision="accepted",
        tenant_id=tenant.tenant_id if tenant is not None else None,
        request=request,
        details={"pipeline": pipeline},
    )
    if audit_response is not None:
        return audit_response

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.config_preview.v1",
            success=True,
            data=preview,
            error=None,
        )
    )


def _portal_allocation_output_path(payload: OutputDirectoryRequest, tenant: Optional[TenantContext]) -> Path:
    if not ALLOWED_OUTPUT_ROOTS:
        raise ValueError("Output allocation requires an authorized root")
    if tenant is not None:
        root = resolve_rejecting_symlink_loops(tenant.workspace_root) / tenant.tenant_id / "outputs"
    else:
        root = REPO_ROOT / "output"
        if not any(root.is_relative_to(allowed) for allowed in ALLOWED_OUTPUT_ROOTS):
            root = ALLOWED_OUTPUT_ROOTS[0] / "outputs"
    return root / payload.request_id / payload.pipeline


@app.post(PORTAL_OUTPUT_DIRECTORY_ROUTE, response_model=OutputDirectoryEnvelope)
async def create_portal_output_directory(request: Request, payload: OutputDirectoryRequest) -> JSONResponse:
    """Allocate one server-owned output folder for the accepted input."""
    action = "output_directory_allocate"
    tenant, denied = await _pilot_tenant_from_request(request, action=action, materialize=False)
    if denied is not None:
        return denied
    if payload.pipeline not in ALLOWED_PIPELINES:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="unsupported pipeline",
            details={"field": "pipeline", "reason": "unsupported_pipeline"},
        )
    denied = await _pilot_enforce_pipeline(
        tenant, pipeline=payload.pipeline, action=action, request=request, materialize=False
    )
    if denied is not None:
        return denied
    denied = await _pilot_enforce_request_paths(
        tenant, {"args": {"input_dir": payload.input_dir}}, action=action, request=request
    )
    if denied is not None:
        return denied
    input_args, _, path_errors = _normalize_operator_payload_paths(payload.pipeline, {"input_dir": payload.input_dir})
    input_dir = None if path_errors else _trusted_existing_dir(input_args["input_dir"], ALLOWED_INPUT_ROOTS)
    if input_dir is None:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="choose an existing authorized input directory",
            details={"field": "input_dir", "reason": "input_dir_required"},
        )
    try:
        output_dir = _portal_allocation_output_path(payload, tenant)
        staged_root = _resolve_untrusted_request_path(str(PORTAL_UPLOAD_ROOT))
        trusted_output_dir = _trusted_creatable_dir(str(output_dir), ALLOWED_OUTPUT_ROOTS)
        if (
            trusted_output_dir is None
            or trusted_output_dir != output_dir
            or any(output_dir.is_relative_to(root) or root.is_relative_to(output_dir) for root in (input_dir, staged_root))
        ):
            raise ValueError("Output must be a separate authorized directory")
        if tenant is not None:
            TenantManager.enforce_tenant_access(tenant, input_dir)
            TenantManager.enforce_tenant_access(tenant, output_dir)
    except (OSError, ValueError, RuntimeError):
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="no separate authorized output directory is available for this input",
            details={"field": "output_dir", "reason": "output_dir_unwritable"},
        )
    actor = _portal_actor_from_request(request)
    owner = verified_actor_owner(tenant.tenant_id, actor) if tenant is not None else "direct"
    denied = await _record_pilot_audit(
        action=action,
        decision="authorized",
        tenant_id=tenant.tenant_id if tenant else None,
        actor=actor,
        request=request,
        details={"pipeline": payload.pipeline},
    )
    if denied is not None:
        return denied
    try:
        await asyncio.to_thread(allocate_output_directory, trusted_output_dir, input_dir=input_dir, owner=owner)
    except OutputDirectoryConflict:
        return _error_response(
            409,
            code="CONFLICT",
            message="output directory request ID already belongs to another allocation",
            details={"field": "request_id", "reason": "output_directory_request_conflict"},
        )
    except (OSError, ArtifactStoreError):
        return _error_response(
            503,
            code="SERVICE_UNAVAILABLE",
            message="could not allocate the output directory",
            details={"field": "output_dir", "reason": "output_directory_unavailable"},
            retriable=True,
        )
    return JSONResponse(
        _api_envelope("tp.orchestrator.output_directory.v1", success=True, data={"output_dir": str(trusted_output_dir)})
    )


@app.post("/v1/portal/events", response_model=PortalEventEnvelope)
async def portal_events(payload: Dict[str, Any]) -> JSONResponse:
    record, reason = _record_portal_event(payload)
    if reason is not None:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="invalid portal telemetry payload",
            details={"field": "payload", "reason": reason},
        )
    assert record is not None
    if PORTAL_EVENT_LOG_PATH is not None:
        await asyncio.to_thread(_persist_portal_event_record, record, PORTAL_EVENT_LOG_PATH)

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.portal_event.v1",
            success=True,
            data={"accepted": True, "event": record},
            error=None,
        )
    )


@app.post("/v1/portal/rum", response_model=PortalRumIngestEnvelope)
async def portal_rum(request: Request, payload: Dict[str, Any]) -> JSONResponse:
    if not _portal_rum_enabled(_portal_actor_from_request(request)):
        return JSONResponse(
            _api_envelope(
                "tp.orchestrator.portal_rum_ingest.v1",
                success=True,
                data={"accepted": False, "disabled": True},
                error=None,
            )
        )

    record, reason = _record_portal_rum(payload, request)
    if reason is not None:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="invalid portal rum payload",
            details={"field": "payload", "reason": reason},
        )
    assert record is not None
    if PORTAL_RUM_LOG_PATH is not None:
        await asyncio.to_thread(_persist_portal_event_record, record, PORTAL_RUM_LOG_PATH)

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.portal_rum_ingest.v1",
            success=True,
            data={"accepted": True, "event": record},
            error=None,
        )
    )


def _upload_receipt_store() -> PostgresUploadReceiptStore:
    from transformation_portal.orchestrator.upload_receipts import PostgresUploadReceiptStore

    records = _configured_operational_record_store()
    return PostgresUploadReceiptStore(database_url=records.database_url)


async def _upload_receipt_context(
    request: Request, *, write: bool = False
) -> tuple[TenantContext | None, str | None, PostgresUploadReceiptStore | None, JSONResponse | None]:
    from transformation_portal.orchestrator.upload_receipts import upload_owner

    if write and not _env_bool("TP_PORTAL_UPLOAD_RECEIPTS_ENABLED", False):
        return None, None, None, _error_response(503, code="SERVICE_UNAVAILABLE", message="upload recovery is unavailable")
    try:
        tenant, error = await _pilot_tenant_from_request(request, action="upload_receipt")
        if error is not None:
            return None, None, None, error
        if tenant is None:
            return None, None, None, _error_response(403, code="FORBIDDEN", message="managed tenant identity is required")
        owner = upload_owner(tenant.tenant_id, _verified_frontdoor_actor(request))
        store = _upload_receipt_store()
    except (IdentityAssertionError, IdentityConfigurationError, ValueError, RuntimeError, OSError):
        return None, None, None, _error_response(503, code="SERVICE_UNAVAILABLE", message="upload recovery is unavailable")
    return tenant, owner, store, None


async def _portal_upload_receipts_capability(request: Request) -> bool:
    if (
        not _env_bool("TP_PORTAL_UPLOAD_RECEIPTS_ENABLED", False)
        or not _portal_staged_uploads_enabled(_portal_actor_from_request(request))
        or not _uses_dispatch_authority()
        or os.name != "posix"
    ):
        return False
    try:
        tenant, owner, store, error = await _upload_receipt_context(request, write=True)
        if error is not None:
            return False
        assert tenant is not None and owner is not None and store is not None
        from transformation_portal.ingest.upload_recovery import UploadBatchLock

        root = _resolved_portal_upload_root()
        path_error = await _pilot_enforce_request_paths(
            tenant, {"args": {"input_dir": str(root)}}, action="upload_capability", request=request
        )
        if path_error is not None:
            return False
        # Probe the migrated table and actual configured root's lock semantics.
        # This reserved probe has no batch directory or upload request identity.
        await store.get(tenant.tenant_id, owner, "00000000-0000-0000-0000-000000000000")
        first = UploadBatchLock(root, "upload_capability_probe")
        try:
            second = UploadBatchLock(root, "upload_capability_probe")
            try:
                return first.acquire() and not second.acquire()
            finally:
                second.close()
        finally:
            first.close()
    except Exception:
        LOGGER.exception("Upload receipt capability unavailable")
        return False


async def _stage_correlated_portal_upload(request: Request, upload_root: Path) -> JSONResponse:
    from transformation_portal.ingest.upload_recovery import (
        UploadBatchLock,
        initialize_batch,
        seal_completion,
        verify_completion,
    )
    from transformation_portal.orchestrator.photographic_admission import drain_owned
    from transformation_portal.orchestrator.upload_receipts import (
        UploadReceiptConflict,
        UploadReceiptExpired,
        UploadReservation,
        validate_upload_request_id,
    )

    try:
        request_id = validate_upload_request_id(request.headers.get("X-TP-Upload-Request-ID", ""))
    except ValueError:
        return _error_response(400, code="INVALID_ARGUMENT", message="invalid upload request ID")
    tenant, owner, store, error = await _upload_receipt_context(request, write=True)
    if error is not None:
        return error
    assert tenant is not None and owner is not None and store is not None
    path_error = await _pilot_enforce_request_paths(
        tenant, {"args": {"input_dir": str(upload_root)}}, action="upload_stage", request=request
    )
    if path_error is not None:
        return path_error
    batch_id = "upload_" + uuid.uuid4().hex
    now = _now()
    reservation = UploadReservation(
        batch_id,
        tenant.tenant_id,
        owner,
        request_id,
        uuid.uuid4().hex,
        str(upload_root / batch_id),
        "staging",
        now,
        now + PORTAL_UPLOAD_TTL_SECONDS,
    )
    lock = None
    parsed = None
    try:
        await store.reserve(reservation)
        lock = UploadBatchLock(upload_root, batch_id)
        await drain_owned(asyncio.to_thread(lock.acquire, blocking=True))
        current = await store.get(tenant.tenant_id, owner, request_id)
        if current is None or current.generation != reservation.generation or current.state != "staging":
            raise RuntimeError("upload staging ownership is unavailable")
        initialize_batch(reservation)
        parsed = await _parse_portal_upload_multipart(request)
        paths = parse_client_manifest_relative_paths(parsed.client_manifest_raw, expected_count=len(parsed.uploads))

        async def finish() -> StagedUploadResult:
            assert parsed is not None

            def stage_and_seal() -> tuple[StagedUploadResult, str, dict[str, Any]]:
                result = stage_upload_batch(
                    upload_root=upload_root,
                    uploads=parsed.uploads,
                    client_manifest_paths=paths,
                    capture_metadata_enabled=_env_bool("TP_PORTAL_UPLOAD_CAPTURE_METADATA_ENABLED", False),
                    now=now,
                    reserved_batch_id=batch_id,
                    cleanup_on_error=False,
                )
                seal_completion(reservation, result)
                digest, data = verify_completion(reservation, max_files=PORTAL_UPLOAD_MAX_FILES)
                return result, digest, data

            result, digest, data = await asyncio.to_thread(stage_and_seal)
            await store.complete(reservation, digest, data)
            return result

        # Disconnects never close the stream or lock while its worker survives.
        result = await drain_owned(finish())
        return JSONResponse(
            _api_envelope("tp.orchestrator.upload_staging.v1", success=True, data=result.to_response_data(), error=None)
        )
    except UploadReceiptExpired:
        return _error_response(409, code="CONFLICT", message="staged upload expired", details={"reason": "upload_expired"})
    except UploadReceiptConflict:
        return _error_response(409, code="CONFLICT", message="upload request ID is already reserved")
    except UploadStagingError as exc:
        return _error_response(
            exc.status_code,
            code=_http_status_error_code(exc.status_code),
            message=exc.message,
            details={"field": exc.field, "reason": exc.reason},
        )
    except HTTPException:
        raise
    except Exception as exc:
        # ASGI receive task groups may wrap a single stream-limit rejection.
        failure: BaseException = exc
        while isinstance(failure, BaseExceptionGroup):
            members = getattr(failure, "exceptions")
            if len(members) != 1:
                break
            failure = members[0]
        if isinstance(failure, HTTPException):
            raise failure
        LOGGER.exception("correlated upload staging failed")
        return _error_response(503, code="SERVICE_UNAVAILABLE", message="upload outcome is unresolved")
    finally:
        if parsed is not None:
            parsed.close()
        if lock is not None:
            lock.close()


@app.get("/v1/uploads/staging/receipts/{request_id}", response_model=UploadReceiptEnvelope)
async def get_portal_upload_receipt(request: Request, request_id: str) -> JSONResponse:
    from transformation_portal.ingest.upload_recovery import UploadBatchLock, verify_completion
    from transformation_portal.orchestrator.photographic_admission import drain_owned
    from transformation_portal.orchestrator.upload_receipts import UploadReceiptExpired, validate_upload_request_id

    try:
        validate_upload_request_id(request_id)
    except ValueError:
        return _error_response(400, code="INVALID_ARGUMENT", message="invalid upload request ID")
    tenant, owner, store, error = await _upload_receipt_context(request)
    if error is not None:
        return error
    assert tenant is not None and owner is not None and store is not None
    try:
        reservation = await store.get(tenant.tenant_id, owner, request_id)
        status, data = "unknown", None
        if reservation is not None:
            if reservation.state in {"deleting", "expired"} or reservation.expires_at <= _now():
                status = "expired"
            else:
                root = _resolved_portal_upload_root()
                batch = Path(reservation.batch_root)
                if batch.parent != root or batch.name != reservation.batch_id:
                    raise ValueError("configured upload root changed")
                path_error = await _pilot_enforce_request_paths(
                    tenant, {"args": {"input_dir": str(batch / "input")}}, action="upload_receipt", request=request
                )
                if path_error is not None:
                    return path_error
                lock = UploadBatchLock(root, reservation.batch_id)
                try:
                    status = "pending"
                    if lock.acquire():
                        try:
                            digest, data = await drain_owned(asyncio.to_thread(verify_completion, reservation))
                            await store.complete(reservation, digest, data)
                            status = "ready"
                        except UploadReceiptExpired:
                            status, data = "expired", None
                        except (OSError, ValueError, KeyError, TypeError):
                            status, data = "unknown", None
                finally:
                    lock.close()
        body = UploadReceiptData.model_validate({"request_id": request_id, "status": status, "receipt": data})
        return JSONResponse(
            UploadReceiptEnvelope(schema="tp.orchestrator.upload_receipt.v1", success=True, data=body, error=None).model_dump(
                mode="json", by_alias=True
            ),
            headers={"Cache-Control": "no-store"},
        )
    except Exception:
        LOGGER.exception("upload receipt lookup failed")
        return _error_response(503, code="SERVICE_UNAVAILABLE", message="upload outcome is unresolved")


@app.post("/v1/uploads/staging", response_model=UploadStagingEnvelope)
async def stage_portal_uploads(request: Request) -> JSONResponse:
    if not _portal_staged_uploads_enabled(_portal_actor_from_request(request)):
        return _error_response(
            404,
            code="NOT_FOUND",
            message="not found",
            details={"path": request.url.path},
        )

    try:
        upload_root = _resolved_portal_upload_root()
    except _PortalValidationReasonError:
        return _error_response(
            503,
            code="SERVICE_UNAVAILABLE",
            message="service unavailable",
            details={"path": request.url.path, "reason": "upload_root_invalid"},
        )

    if "X-TP-Upload-Request-ID" in request.headers:
        return await _stage_correlated_portal_upload(request, upload_root)

    parsed_payload: Optional[_ParsedPortalUploadPayload] = None
    try:
        parsed_payload = await _parse_portal_upload_multipart(request)
        if not parsed_payload.uploads:
            return _error_response(
                400,
                code="INVALID_ARGUMENT",
                message="at least one upload file is required",
                details={"field": "files", "reason": "files_required"},
            )

        client_manifest_paths = parse_client_manifest_relative_paths(
            parsed_payload.client_manifest_raw,
            expected_count=len(parsed_payload.uploads),
        )
        from transformation_portal.orchestrator.photographic_admission import drain_owned

        result = await drain_owned(
            asyncio.to_thread(
                stage_upload_batch,
                upload_root=upload_root,
                uploads=parsed_payload.uploads,
                client_manifest_paths=client_manifest_paths,
                capture_metadata_enabled=_env_bool("TP_PORTAL_UPLOAD_CAPTURE_METADATA_ENABLED", False),
                capture_metadata_config_path=DEFAULT_CAPTURE_METADATA_CONFIG_PATH,
                capture_metadata_schema_path=DEFAULT_CAPTURE_METADATA_SCHEMA_PATH,
                now=_now(),
            )
        )
    except UploadStagingError as exc:
        return _error_response(
            exc.status_code,
            code=_http_status_error_code(exc.status_code),
            message=exc.message,
            details={"field": exc.field, "reason": exc.reason},
        )
    finally:
        if parsed_payload is not None:
            parsed_payload.close()

    return JSONResponse(
        _api_envelope(
            "tp.orchestrator.upload_staging.v1",
            success=True,
            data=result.to_response_data(),
            error=None,
        )
    )


def _job_submission_writes_enabled() -> bool:
    """Intent plus configured durable providers; never advertise memory parity."""
    return (
        _env_bool("TP_JOB_SUBMISSION_RECOVERY_ENABLED", False)
        and PILOT_CONTROL_PLANE_ENABLED
        and os.getenv("TP_ORCHESTRATOR_STATE_BACKEND", "memory").strip().lower() == "postgres"
        and _uses_dispatch_authority()
        and bool(os.getenv("TP_DATABASE_URL", "").strip())
        and bool(os.getenv("TP_ORCHESTRATOR_EXECUTION_ROOT", "").strip())
    )


def _submission_conflict_response() -> JSONResponse:
    return _error_response(
        409,
        code="CONFLICT",
        message="submission key already binds another intent",
        details={"reason": "submission_intent_conflict"},
    )


def _submission_provider_unavailable() -> JSONResponse:
    return _error_response(
        503,
        code="SERVICE_UNAVAILABLE",
        message="durable submission recovery is unavailable",
        details={"reason": "submission_recovery_unavailable"},
    )


async def _submission_response(
    receipt: SubmissionReceipt, tenant: TenantContext, request: Optional[Request], api_version: str, *, as_lookup: bool
) -> JSONResponse:
    denied = await _pilot_enforce_pipeline(
        tenant, pipeline=receipt.pipeline, action="submission_read", request=request, materialize=False
    )
    if denied is not None:
        return denied
    if receipt.retired and not as_lookup:
        return _error_response(
            410,
            code="SUBMISSION_EXPIRED",
            message="the admitted job projection is no longer retained",
            details={"job_id": receipt.job_id, "request_id": receipt.key, "reason": "submission_expired"},
        )
    try:
        brief = JobBriefData.model_validate({"id": receipt.job_id, "state": receipt.state})
    except ValidationError:
        return _repository_unavailable_response()
    if not receipt.retired:
        brief.events_url = _job_events_url(receipt.job_id, api_version=api_version)
    envelope = (
        JobSubmissionEnvelope(
            schema="tp.orchestrator.job_submission.v1",
            success=True,
            data=JobSubmissionData(
                request_id=receipt.key,
                intent_sha256=receipt.intent_sha256,
                status="expired" if receipt.retired else "accepted",
                job=brief,
            ),
            error=None,
        )
        if as_lookup
        else JobEnvelope(schema="tp.orchestrator.job.v1", success=True, data=brief, error=None)
    )
    return JSONResponse(envelope.model_dump(mode="json", by_alias=True, exclude_unset=True))


def _submission_owner_from_request(request: Request, tenant: Optional[TenantContext]) -> str:
    if (
        tenant is None
        or not PILOT_CONTROL_PLANE_ENABLED
        or os.getenv("TP_ORCHESTRATOR_STATE_BACKEND", "memory").strip().lower() != "postgres"
    ):
        raise IdentityConfigurationError("durable verified submission scope unavailable")
    return submission_owner(tenant.tenant_id, _verified_frontdoor_actor(request))


async def _prepare_submission(
    request: Optional[Request],
    payload: Dict[str, Any],
    tenant: Optional[TenantContext],
    api_version: str,
    *,
    prepared: Optional[SubmissionIdentity] = None,
) -> tuple[Optional[SubmissionIdentity], Optional[JSONResponse]]:
    if request is None:
        # Preserve trusted direct callers that have no HTTP submission identity.
        return None, None
    key = request.headers.get("idempotency-key")
    if key is None:
        return None, None
    if tenant is None:
        return None, _submission_provider_unavailable()
    denied = await _pilot_enforce_pipeline(
        tenant, pipeline=str(payload.get("pipeline") or "").strip(), action="job_create", request=request, materialize=False
    )
    if denied is not None:
        return None, denied
    try:
        identity = SubmissionIdentity(
            validate_submission_key(key), _submission_owner_from_request(request, tenant), submission_intent(payload)
        )
    except (IdentityConfigurationError, IdentityAssertionError):
        return None, _submission_provider_unavailable()
    except ValueError:
        return None, _error_response(400, code="INVALID_ARGUMENT", message="invalid submission identity")
    if prepared is not None and prepared != identity:
        return None, _error_response(400, code="INVALID_ARGUMENT", message="submission identity does not match request")
    try:
        receipt = await get_operational_record_store().submission_receipt(
            tenant.tenant_id, identity.owner_sha256, identity.key
        )
    except Exception:  # noqa: BLE001 - no unkeyed fallback when durable lookup fails
        LOGGER.exception("durable submission lookup failed")
        return None, _submission_provider_unavailable()
    if receipt is not None:
        denied = await _pilot_enforce_pipeline(
            tenant, pipeline=receipt.pipeline, action="submission_read", request=request, materialize=False
        )
        if denied is not None:
            return None, denied
        if receipt.intent_sha256 != identity.intent_sha256:
            return None, _submission_conflict_response()
        return None, await _submission_response(receipt, tenant, request, api_version, as_lookup=False)
    if not _job_submission_writes_enabled():
        return None, _submission_provider_unavailable()
    return identity, None


async def _get_submission(request: Request, request_id: str, api_version: str) -> JSONResponse:
    tenant, denied = await _pilot_tenant_from_request(request, action="submission_read", materialize=False)
    if denied is not None:
        return denied
    if tenant is None:
        return _submission_provider_unavailable()
    try:
        key = validate_submission_key(request_id)
        owner = _submission_owner_from_request(request, tenant)
    except (IdentityConfigurationError, IdentityAssertionError):
        return _submission_provider_unavailable()
    except ValueError:
        return _error_response(400, code="INVALID_ARGUMENT", message="invalid submission identity")
    try:
        receipt = await get_operational_record_store().submission_receipt(tenant.tenant_id, owner, key)
    except Exception:  # noqa: BLE001 - never interpret provider failure as absence
        LOGGER.exception("durable submission receipt unavailable")
        return _submission_provider_unavailable()
    if receipt is None:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="no committed submission receipt is available",
            details={"reason": "submission_not_committed"},
        )
    return await _submission_response(receipt, tenant, request, api_version, as_lookup=True)


async def get_submission_http(request: Request, request_id: str) -> JSONResponse:
    return await _get_submission(request, request_id, "v1")


async def get_submission_v2_http(request: Request, request_id: str) -> JSONResponse:
    return await _get_submission(request, request_id, "v2")


async def create_job(
    payload: Dict[str, Any],
    *,
    portal_actor: Optional[Mapping[str, Any]] = None,
    pilot_tenant: Optional[TenantContext] = None,
    request: Optional[Request] = None,
    submission: Optional[SubmissionIdentity] = None,
) -> JSONResponse:
    return await _create_job(
        payload,
        api_version="v1",
        portal_actor=portal_actor,
        pilot_tenant=pilot_tenant,
        request=request,
        submission=submission,
    )


async def create_job_v2(
    payload: Dict[str, Any],
    *,
    portal_actor: Optional[Mapping[str, Any]] = None,
    pilot_tenant: Optional[TenantContext] = None,
    request: Optional[Request] = None,
    submission: Optional[SubmissionIdentity] = None,
) -> JSONResponse:
    return await _create_job(
        payload,
        api_version="v2",
        portal_actor=portal_actor,
        pilot_tenant=pilot_tenant,
        request=request,
        submission=submission,
    )


async def create_job_http(request: Request, payload: Dict[str, Any]) -> JSONResponse:
    tenant, tenant_error = await _pilot_tenant_from_request(
        request, action="job_create", materialize=request is None or request.headers.get("idempotency-key") is None
    )
    if tenant_error is not None:
        return tenant_error
    submission, recovered = await _prepare_submission(request, payload, tenant, "v1")
    if recovered is not None:
        return recovered
    if submission is not None:
        tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_create")
        if tenant_error is not None:
            return tenant_error
    path_error = await _pilot_enforce_request_paths(tenant, payload, action="job_create", request=request)
    if path_error is not None:
        return path_error
    return await create_job(
        payload,
        portal_actor=_portal_actor_from_request(request),
        pilot_tenant=tenant,
        request=request,
        **({"submission": submission} if submission is not None else {}),
    )


async def create_job_v2_http(request: Request, payload: Dict[str, Any]) -> JSONResponse:
    tenant, tenant_error = await _pilot_tenant_from_request(
        request, action="job_create", materialize=request is None or request.headers.get("idempotency-key") is None
    )
    if tenant_error is not None:
        return tenant_error
    submission, recovered = await _prepare_submission(request, payload, tenant, "v2")
    if recovered is not None:
        return recovered
    if submission is not None:
        tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_create")
        if tenant_error is not None:
            return tenant_error
    path_error = await _pilot_enforce_request_paths(tenant, payload, action="job_create", request=request)
    if path_error is not None:
        return path_error
    return await create_job_v2(
        payload,
        portal_actor=_portal_actor_from_request(request),
        pilot_tenant=tenant,
        request=request,
        **({"submission": submission} if submission is not None else {}),
    )


async def _create_job(
    payload: Dict[str, Any],
    *,
    api_version: str = "v1",
    portal_actor: Optional[Mapping[str, Any]] = None,
    pilot_tenant: Optional[TenantContext] = None,
    request: Optional[Request] = None,
    submission: Optional[SubmissionIdentity] = None,
) -> JSONResponse:
    if request is not None and request.headers.get("idempotency-key") is not None:
        # A receipt can commit between the route lookup and this entry. Rebind
        # the original intent and current signed scope before mutable previews.
        tenant, denied = await _pilot_tenant_from_request(request, action="job_create", materialize=False)
        if denied is not None:
            return denied
        submission, recovered = await _prepare_submission(request, payload, tenant, api_version, prepared=submission)
        if recovered is not None:
            return recovered
        tenant, denied = await _pilot_tenant_from_request(request, action="job_create")
        if denied is not None:
            return denied
        pilot_tenant = tenant
        portal_actor = _portal_actor_from_request(request)
        path_error = await _pilot_enforce_request_paths(tenant, payload, action="job_create", request=request)
        if path_error is not None:
            return path_error
    elif submission is not None:
        return _submission_provider_unavailable()
    try:
        preview_kwargs: Dict[str, Any] = {"archive_index_scan_mode": "full"}
        if portal_actor is not None:
            preview_kwargs["portal_actor"] = portal_actor
        if pilot_tenant is not None:
            preview_kwargs["tenant"] = pilot_tenant
        preview = await _build_config_preview_threaded(payload, **preview_kwargs)
    except ValueError:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message=_portal_safe_error_message("unsupported_pipeline"),
            details={"field": "payload", "reason": "unsupported_pipeline"},
        )

    pipeline = str(preview.get("pipeline") or payload.get("pipeline") or "").strip()
    pipeline_error = await _pilot_enforce_pipeline(
        pilot_tenant,
        pipeline=pipeline,
        action="job_create",
        request=request,
    )
    if pipeline_error is not None:
        return pipeline_error

    preview_errors = preview.get("field_errors") or []
    if preview_errors:
        first_error = preview_errors[0] if isinstance(preview_errors[0], dict) else {}
        field = str(first_error.get("field") or "payload")
        reason = _portal_reason_code(first_error.get("code"))
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message=_portal_issue_public_message(first_error, field=field),
            details={"field": field, "reason": reason},
        )

    validated_request = _validated_job_create_request(payload)
    if isinstance(validated_request, JSONResponse):
        return validated_request

    readiness_snapshot = preview.get("readiness")
    if not isinstance(readiness_snapshot, dict):
        readiness_snapshot = _evaluate_pipeline_readiness(
            pipeline,
            preview.get("execution_args") if isinstance(preview.get("execution_args"), dict) else {},
            require_dispatch_inputs=True,
        )
    try:
        _enforce_job_readiness_preflight(pipeline, readiness_snapshot)
    except JobPreflightError as exc:
        status_code = int(exc.status_code)
        field = str(exc.field or "payload")
        reason = _portal_reason_code(exc.reason)
        del exc
        return _error_response(
            status_code,
            code="INVALID_ARGUMENT",
            message=_portal_safe_error_message(reason, field=field),
            details={"field": field, "reason": reason},
        )

    execution_args = preview.get("execution_args")
    if not isinstance(execution_args, dict):
        execution_args = {}

    try:
        _enforce_dispatch_value_preflight(pipeline, execution_args)
    except JobPreflightError as exc:
        status_code = int(exc.status_code)
        field = str(exc.field or "payload")
        reason = _portal_reason_code(exc.reason)
        del exc
        return _error_response(
            status_code,
            code="INVALID_ARGUMENT",
            message=_portal_safe_error_message(reason, field=field),
            details={"field": field, "reason": reason},
        )

    try:
        # Read-only filesystem preflight: validates paths and returns the
        # trusted dispatch paths. Materialise output_dir *after* admission
        # succeeds so tenant/admission rejects never leave empty directories.
        filesystem_preflight = _enforce_dispatch_filesystem_preflight(pipeline, execution_args)
        _pilot_enforce_dispatch_filesystem_tenant(
            pilot_tenant,
            filesystem_preflight,
            pipeline=pipeline,
        )
        trusted_output_dir = filesystem_preflight.output_dir
    except JobPreflightError as exc:
        status_code = int(exc.status_code)
        field = str(exc.field or "payload")
        reason = _portal_reason_code(exc.reason)
        del exc
        return _error_response(
            status_code,
            code="INVALID_ARGUMENT",
            message=_portal_safe_error_message(reason, field=field),
            details={"field": field, "reason": reason},
        )

    try:
        if pipeline in MANAGED_PHOTOGRAPHY_PIPELINES:
            # Photography has no request-derived command surface. Only the immutable plan
            # consumer may construct its fixed worker command after admission.
            if not _uses_dispatch_authority():
                raise ValueError(f"{pipeline} requires immutable distributed dispatch")
            argv = []
        else:
            argv = _argv_from_request(payload, execution_args=execution_args)
    except ValueError as exc:
        reason = _portal_reason_from_exception(exc)
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message=_portal_safe_error_message(reason),
            details={"field": "payload", "reason": reason},
        )

    try:
        repo = _job_repository()
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()

    if _uses_dispatch_authority():
        return await _create_distributed_job(
            payload=payload,
            pipeline=pipeline,
            execution_args=execution_args,
            argv=argv,
            trusted_output_dir=trusted_output_dir,
            pilot_tenant=pilot_tenant,
            portal_actor=portal_actor,
            request=request,
            api_version=api_version,
            **({"submission": submission} if submission is not None else {}),
        )

    await _cleanup_expired_jobs(_now(), force=False)
    async with JOB_ADMISSION_LOCK:
        try:
            active_jobs = await _active_job_count()
        except Exception:  # noqa: BLE001 - admission must not fall back to stale cache
            LOGGER.exception("job repository active-count check failed")
            return _repository_unavailable_response()
        if active_jobs >= MAX_CONCURRENT_JOBS:
            job_admission_headers = _rate_limit_response_headers(
                limit=MAX_CONCURRENT_JOBS,
                remaining=0,
                retry_after=JOB_ADMISSION_RETRY_AFTER_SECONDS,
                reset_epoch=int(_now()) + JOB_ADMISSION_RETRY_AFTER_SECONDS,
            )
            return _error_response(
                429,
                code="RATE_LIMITED",
                message="too many active jobs; try again later",
                details={
                    "active_jobs": active_jobs,
                    "max_concurrent_jobs": MAX_CONCURRENT_JOBS,
                },
                headers=job_admission_headers,
            )
        if pilot_tenant is not None and PILOT_MAX_ACTIVE_JOBS_PER_TENANT > 0:
            try:
                tenant_active_jobs = await _pilot_active_job_count_for_tenant(repo, pilot_tenant.tenant_id)
            except Exception:  # noqa: BLE001 - admission must not fall back to stale tenant counts
                LOGGER.exception("tenant active-count check failed for %s", pilot_tenant.tenant_id)
                return _repository_unavailable_response()
            if tenant_active_jobs >= PILOT_MAX_ACTIVE_JOBS_PER_TENANT:
                audit_response = await _record_pilot_audit(
                    action="tenant_admission",
                    decision="rejected",
                    tenant_id=pilot_tenant.tenant_id,
                    actor=portal_actor,
                    request=request,
                    details={
                        "action": "job_create",
                        "reason": "tenant_active_job_quota_exceeded",
                        "active_jobs": tenant_active_jobs,
                        "max_active_jobs": PILOT_MAX_ACTIVE_JOBS_PER_TENANT,
                    },
                )
                if audit_response is not None:
                    return audit_response
                tenant_admission_headers = _rate_limit_response_headers(
                    limit=PILOT_MAX_ACTIVE_JOBS_PER_TENANT,
                    remaining=0,
                    retry_after=JOB_ADMISSION_RETRY_AFTER_SECONDS,
                    reset_epoch=int(_now()) + JOB_ADMISSION_RETRY_AFTER_SECONDS,
                )
                return _error_response(
                    429,
                    code="RATE_LIMITED",
                    message="too many active jobs for tenant; try again later",
                    details={
                        "active_jobs": tenant_active_jobs,
                        "max_active_jobs": PILOT_MAX_ACTIVE_JOBS_PER_TENANT,
                    },
                    headers=tenant_admission_headers,
                )
        # Materialise output_dir only after admission succeeds so 429-rejected
        # requests never leave behind directories on disk. Track whether the
        # directory existed before we materialised it so the dispatch
        # rollback path below can clean up an empty dir we just created
        # without ever touching a pre-existing one.
        output_dir_existed_pre_dispatch = trusted_output_dir is not None and trusted_output_dir.is_dir()
        try:
            _materialize_dispatch_output_dir(pipeline, trusted_output_dir)
        except JobPreflightError as exc:
            status_code = int(exc.status_code)
            field = str(exc.field or "payload")
            reason = _portal_reason_code(exc.reason)
            del exc
            return _error_response(
                status_code,
                code="INVALID_ARGUMENT",
                message=_portal_safe_error_message(reason, field=field),
                details={"field": field, "reason": reason},
            )
        jid = "job_" + uuid.uuid4().hex[:8]
        effective_request = {"pipeline": pipeline, "args": dict(execution_args)}
        if pilot_tenant is not None:
            effective_request["tenant_id"] = pilot_tenant.tenant_id
        audit_response = await _record_pilot_audit(
            action="job_create",
            decision="accepted",
            tenant_id=pilot_tenant.tenant_id if pilot_tenant is not None else None,
            job_id=jid,
            actor=portal_actor,
            request=request,
            details={"pipeline": pipeline},
        )
        if audit_response is not None:
            if trusted_output_dir is not None and not output_dir_existed_pre_dispatch:
                with suppress(OSError):
                    trusted_output_dir.rmdir()
            return audit_response
        job = Job(id=jid, created_at=_now(), request=payload, effective_request=effective_request)
        try:
            from transformation_portal.orchestrator.storage.postgres import PostgresJobRepository

            if isinstance(repo, PostgresJobRepository):
                read_paths: tuple[str, ...] = ()
                if pipeline in ARCHIVE_GATE_PIPELINES:
                    from transformation_portal.orchestrator.execution_dispatch import archive_command_read_paths

                    read_paths = archive_command_read_paths(pipeline, argv)
                await repo.create(_record_from_job(job), upload_read_paths=read_paths, upload_read_base=REPO_ROOT)
            else:
                await repo.create(_record_from_job(job))
        except Exception:  # noqa: BLE001 - create failures must fail closed and stay redacted
            LOGGER.exception("job repository create failed for %s", jid)
            if trusted_output_dir is not None and not output_dir_existed_pre_dispatch:
                with suppress(OSError):
                    trusted_output_dir.rmdir()
            return _repository_unavailable_response()
        _cache_runtime_job(job)

    try:
        await _dispatch_job(job, argv, pipeline=pipeline)
    except _DispatchError:
        # Broker enqueue raised after we already admitted the job. The
        # enqueue may have partially succeeded; roll back the repository
        # row/runtime cache and let the client retry. Detailed cause is logged inside
        # ``_dispatch_job``. Also reclaim the materialised output_dir
        # when WE created it and it is still empty — pre-existing dirs
        # and dirs with content are left untouched because ``rmdir``
        # silently fails on non-empty directories.
        rollback_delete_failed = False
        try:
            await repo.delete(jid)
        except Exception:  # noqa: BLE001 - leaving an admitted row would be unsafe
            rollback_delete_failed = True
            LOGGER.exception("job repository rollback delete failed for %s", jid)
        finally:
            JOBS.pop(jid, None)
            EVENT_SUBSCRIBERS.pop(jid, None)
            _LAST_EVENT_PERSISTED_AT.pop(jid, None)
            if trusted_output_dir is not None and not output_dir_existed_pre_dispatch:
                with suppress(OSError):
                    trusted_output_dir.rmdir()
        if rollback_delete_failed:
            return _repository_unavailable_response()
        return _error_response(
            503,
            code="QUEUE_UNAVAILABLE",
            message="job admission queue is temporarily unavailable; please retry",
            details={"job_id": jid},
        )

    # Phase 1.D: construct a Pydantic envelope so the wire shape is
    # validated at runtime (Pydantic raises on bad field types / missing
    # required fields). Serialize through ``model_dump(by_alias=True,
    # exclude_unset=True)`` to preserve byte-identity with the legacy
    # ``_api_envelope`` helper (verified by
    # ``tests/orchestrator/test_envelope_runtime_validation.py``).
    return JSONResponse(
        JobEnvelope(
            schema="tp.orchestrator.job.v1",
            success=True,
            data=JobBriefData.model_validate(
                {
                    "id": jid,
                    "state": job.state,
                    "events_url": _job_events_url(jid, api_version=api_version),
                }
            ),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def list_jobs(limit: int = JOB_LIST_LIMIT) -> JSONResponse:
    return await _list_jobs(limit=limit, api_version="v1")


async def list_jobs_v2(limit: int = JOB_LIST_LIMIT) -> JSONResponse:
    return await _list_jobs(limit=limit, api_version="v2")


async def list_jobs_http(request: Request, limit: int = JOB_LIST_LIMIT) -> JSONResponse:
    return await _list_jobs(request=request, limit=limit, api_version="v1")


async def list_jobs_v2_http(request: Request, limit: int = JOB_LIST_LIMIT) -> JSONResponse:
    return await _list_jobs(request=request, limit=limit, api_version="v2")


async def _list_jobs(
    *,
    request: Optional[Request] = None,
    limit: int = JOB_LIST_LIMIT,
    api_version: str = "v1",
) -> JSONResponse:
    await _cleanup_expired_jobs(_now(), force=False)
    bounded_limit = max(1, min(limit, JOB_LIST_LIMIT))
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_list")
    if tenant_error is not None:
        return tenant_error
    try:
        records, total = await _job_repository().list(limit=None if tenant is not None else bounded_limit)
    except Exception:  # noqa: BLE001 - never fall back to stale runtime cache
        LOGGER.exception("job repository list failed")
        return _repository_unavailable_response()
    if tenant is not None:
        records = [record for record in records if _record_tenant_id(record) == tenant.tenant_id]
        total = len(records)
        records = records[:bounded_limit]

    jobs = [_overlay_runtime_state(_job_from_record(record), JOBS.get(record.id)) for record in records]
    serialized = [_serialize_job(job, include_logs=False, api_version=api_version) for job in jobs]

    # Phase 1.D: construct via Pydantic for runtime validation, then
    # serialize with ``exclude_unset=True`` so optional Job fields the
    # legacy serializer omits when ``include_logs=False`` (notably
    # ``logs_tail``) stay absent on the wire.
    return JSONResponse(
        JobsListEnvelope(
            schema="tp.orchestrator.jobs.v1",
            success=True,
            data=JobsListData(
                jobs=[JobStatusData(**entry) for entry in serialized],
                total=total,
                returned=len(serialized),
            ),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def get_job(job_id: str, include_logs: bool = True) -> JSONResponse:
    return await _get_job(job_id, include_logs=include_logs, api_version="v1")


async def get_job_v2(job_id: str, include_logs: bool = True) -> JSONResponse:
    return await _get_job(job_id, include_logs=include_logs, api_version="v2")


async def get_job_http(request: Request, job_id: str, include_logs: bool = True) -> JSONResponse:
    return await _get_job(job_id, request=request, include_logs=include_logs, api_version="v1")


async def get_job_v2_http(request: Request, job_id: str, include_logs: bool = True) -> JSONResponse:
    return await _get_job(job_id, request=request, include_logs=include_logs, api_version="v2")


async def _get_job(
    job_id: str,
    *,
    request: Optional[Request] = None,
    include_logs: bool = True,
    api_version: str = "v1",
) -> JSONResponse:
    await _cleanup_expired_jobs(_now(), force=False)
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_read")
    if tenant_error is not None:
        return tenant_error
    try:
        job = await _load_job_view(job_id)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    if not job:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="job not found",
            details={"job_id": job_id},
        )
    tenant_access_error = await _pilot_enforce_job_tenant(tenant, job, action="job_read", request=request)
    if tenant_access_error is not None:
        return tenant_access_error
    # Phase 1.D: construct via Pydantic for runtime validation, then
    # serialize with ``exclude_unset=True`` so the optional
    # ``logs_tail`` default (None) is omitted when the legacy
    # ``_serialize_job`` does not include it (``include_logs=False``).
    return JSONResponse(
        JobStatusEnvelope(
            schema="tp.orchestrator.job_status.v1",
            success=True,
            data=JobStatusData(**_serialize_job(job, include_logs=bool(include_logs), api_version=api_version)),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def get_job_artifact(job_id: str, artifact_path: str) -> Response:
    return await _get_job_artifact(job_id, artifact_path)


async def get_job_artifact_v2(job_id: str, artifact_path: str) -> Response:
    return await _get_job_artifact(job_id, artifact_path)


async def get_job_artifact_http(request: Request, job_id: str, artifact_path: str) -> Response:
    return await _get_job_artifact(job_id, artifact_path, request=request)


async def get_job_artifact_v2_http(request: Request, job_id: str, artifact_path: str) -> Response:
    return await _get_job_artifact(job_id, artifact_path, request=request)


async def delete_job_artifacts(job_id: str) -> JSONResponse:
    return await _delete_job_artifacts(job_id, api_version="v1")


async def delete_job_artifacts_v2(job_id: str) -> JSONResponse:
    return await _delete_job_artifacts(job_id, api_version="v2")


async def delete_job_artifacts_http(request: Request, job_id: str) -> JSONResponse:
    return await _delete_job_artifacts(job_id, request=request, api_version="v1")


async def delete_job_artifacts_v2_http(request: Request, job_id: str) -> JSONResponse:
    return await _delete_job_artifacts(job_id, request=request, api_version="v2")


async def _get_job_artifact(
    job_id: str,
    artifact_path: str,
    *,
    request: Optional[Request] = None,
) -> Response:
    await _cleanup_expired_jobs(_now(), force=False)
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="artifact_fetch")
    if tenant_error is not None:
        return tenant_error
    try:
        job = await _load_job_view(job_id)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    if not job:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="job not found",
            details={"job_id": job_id},
        )
    tenant_access_error = await _pilot_enforce_job_tenant(tenant, job, action="artifact_fetch", request=request)
    if tenant_access_error is not None:
        return tenant_access_error

    reason_code: Optional[str]
    try:
        requested_relative_path = _normalize_artifact_relative_path(artifact_path)
    except InvalidArtifactPathError:
        reason_code = "invalid_artifact_path"
    except AbsoluteArtifactPathError:
        reason_code = "absolute_artifact_path"
    except ArtifactPathOutsideJobOutputDirError:
        reason_code = "artifact_path_outside_job_output_dir"
    except ArtifactPathValidationError:
        reason_code = "invalid_artifact_path"
    else:
        reason_code = None

    if reason_code is not None:
        LOGGER.warning(
            "Rejected artifact path for job %s with reason %s",
            job_id,
            reason_code,
        )
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="invalid artifact path",
            details={"job_id": job_id, "reason": reason_code},
        )

    if _artifacts_deleted(job):
        return _error_response(
            410,
            code="ARTIFACT_DELETED",
            message="artifact deleted",
            details={"job_id": job_id, "path": requested_relative_path},
        )

    if _uses_dispatch_authority():
        return await _get_committed_artifact(job, requested_relative_path, tenant=tenant, request=request)

    known_paths = _artifact_known_relative_paths(job)
    if not known_paths:
        if _hydrate_artifact_lookup_from_items(job):
            await _persist_job_artifact_metadata(job, fail_closed=False)
        else:
            # Fingerprint computation can do bounded synchronous IO; offload
            # the indexing pass to a worker thread to keep the event loop
            # responsive for SSE subscribers and concurrent API callers.
            await asyncio.to_thread(_index_job_run_artifacts, job)
            await _persist_job_artifact_metadata(job, fail_closed=False)
        known_paths = _artifact_known_relative_paths(job)
    if requested_relative_path not in known_paths:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="artifact not found",
            details={"job_id": job_id, "path": requested_relative_path},
        )

    storage_job_id = _artifact_storage_job_id(job)
    audit_response = await _record_pilot_audit(
        action="artifact_fetch",
        decision="accepted",
        tenant_id=tenant.tenant_id if tenant is not None else _job_tenant_id(job),
        job_id=job.id,
        request=request,
        details={"path": requested_relative_path},
    )
    if audit_response is not None:
        return audit_response

    if not job.artifact_store_mirrored:
        try:
            await _mirror_job_artifacts_to_store(job, fail_closed_on_repository=True)
        except _JobRepositoryUnavailable:
            return _repository_unavailable_response()

    try:
        store = _artifact_store()
    except Exception as exc:  # noqa: BLE001 - config/client setup failure
        LOGGER.exception("artifact store unavailable for job %s", job_id)
        return _error_response(
            503,
            code="ARTIFACT_STORE_UNAVAILABLE",
            message="artifact store unavailable",
            details={"job_id": job_id, "reason": "artifact_store_unavailable"},
            retriable=True,
        )

    if store.backend == "s3":
        try:
            metadata = await store.head(storage_job_id, requested_relative_path)
            response_headers = _artifact_response_headers_for_relative_path(requested_relative_path)
            if _artifact_stream_requested(request):
                stream = await store.open_bytes(storage_job_id, requested_relative_path)
                return StreamingResponse(stream, media_type=metadata.content_type, headers=response_headers)
            presigned_url = await store.presign_get(
                storage_job_id,
                requested_relative_path,
                expires_seconds=ARTIFACT_PRESIGN_EXPIRES_SECONDS,
                content_type=metadata.content_type,
                content_disposition=response_headers.get("Content-Disposition"),
                cache_control=response_headers.get("Cache-Control"),
            )
        except StoreArtifactNotFoundError:
            if _artifact_mirror_failed_for_path(job, requested_relative_path):
                return _error_response(
                    503,
                    code="ARTIFACT_STORE_UNAVAILABLE",
                    message="artifact store unavailable",
                    details={"job_id": job_id, "reason": "artifact_store_mirror_failed"},
                    retriable=True,
                )
            return _error_response(
                404,
                code="NOT_FOUND",
                message="artifact not found",
                details={"job_id": job_id, "path": requested_relative_path},
            )
        except StoreArtifactPathValidationError:
            return _error_response(
                400,
                code="INVALID_ARGUMENT",
                message="invalid artifact path",
                details={"job_id": job_id, "reason": "invalid_artifact_path"},
            )
        except ArtifactStoreError as exc:
            LOGGER.exception("artifact store failed while serving job %s artifact %s", job_id, requested_relative_path)
            return _error_response(
                503,
                code="ARTIFACT_STORE_UNAVAILABLE",
                message="artifact store unavailable",
                details={"job_id": job_id, "reason": "artifact_store_operation_failed"},
                retriable=True,
            )
        if not presigned_url:
            return _error_response(
                503,
                code="ARTIFACT_STORE_UNAVAILABLE",
                message="artifact store unavailable",
                details={"job_id": job_id, "reason": "presign_unavailable"},
                retriable=True,
            )
        return RedirectResponse(
            url=presigned_url,
            status_code=307,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    try:
        metadata = await store.head(storage_job_id, requested_relative_path)
        stream = await store.open_bytes(storage_job_id, requested_relative_path)
        return StreamingResponse(
            stream,
            media_type=metadata.content_type,
            headers=_artifact_response_headers_for_relative_path(requested_relative_path),
        )
    except (StoreArtifactNotFoundError, ArtifactStoreError):
        LOGGER.debug("artifact store miss for %s/%s; falling back to legacy local lookup", job_id, requested_relative_path)

    resolved_artifact = job.artifact_lookup.get(requested_relative_path)
    if resolved_artifact is None:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="artifact not found",
            details={"job_id": job_id, "path": requested_relative_path},
        )

    try:
        _, resolved_artifact, relative_path = _validate_resolved_job_artifact_path(job, resolved_artifact)
    except (ValueError, FileNotFoundError):
        return _error_response(
            404,
            code="NOT_FOUND",
            message="artifact not found",
            details={"job_id": job_id, "path": requested_relative_path},
        )

    if not resolved_artifact.exists() or not resolved_artifact.is_file():
        return _error_response(
            404,
            code="NOT_FOUND",
            message="artifact not found",
            details={"job_id": job_id, "path": relative_path},
        )

    return FileResponse(
        resolved_artifact,
        media_type=_artifact_content_type(resolved_artifact),
        headers=_artifact_response_headers(resolved_artifact),
    )


async def _delete_job_artifacts(
    job_id: str,
    *,
    request: Optional[Request] = None,
    api_version: str = "v1",
) -> JSONResponse:
    await _cleanup_expired_jobs(_now(), force=False)
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="artifact_delete")
    if tenant_error is not None:
        return tenant_error
    try:
        job = await _load_job_view(job_id)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    if not job:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="job not found",
            details={"job_id": job_id},
        )
    tenant_access_error = await _pilot_enforce_job_tenant(tenant, job, action="artifact_delete", request=request)
    if tenant_access_error is not None:
        return tenant_access_error
    if not _job_artifacts_finalized(job):
        return _error_response(
            409,
            code="CONFLICT",
            message="artifacts cannot be deleted for an active job",
            details={"job_id": job_id, "state": job.state},
        )
    if not _artifacts_deleted(job) or (
        _uses_dispatch_authority() and _artifact_lifecycle(job).get("deletion_status") != "deleted"
    ):
        audit_response = await _record_pilot_audit(
            action="artifact_delete",
            decision="accepted",
            tenant_id=tenant.tenant_id if tenant is not None else _job_tenant_id(job),
            job_id=job.id,
            request=request,
            details={"reason": "explicit_delete"},
        )
        if audit_response is not None:
            return audit_response
        try:
            await _persist_job_artifact_metadata(job, fail_closed=True)
            deleted = await _delete_job_artifacts_for_job(
                job,
                reason="explicit_delete",
                fail_closed_on_repository=True,
            )
        except _AmbiguousLegacyArtifactOwnership:
            return _error_response(
                409,
                code="CONFLICT",
                message="legacy artifact ownership is ambiguous",
                details={"job_id": job_id, "reason": "ambiguous_artifact_ownership"},
            )
        except _JobRepositoryUnavailable:
            return _repository_unavailable_response()
        if deleted is None:
            return _error_response(
                503,
                code="ARTIFACT_STORE_UNAVAILABLE",
                message="artifact store unavailable",
                details={"job_id": job_id},
                retriable=True,
            )
    return JSONResponse(
        JobStatusEnvelope(
            schema="tp.orchestrator.job_status.v1",
            success=True,
            data=JobStatusData(**_serialize_job(job, include_logs=True, api_version=api_version)),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def cancel_job(job_id: str) -> JSONResponse:
    return await _cancel_job(job_id)


async def cancel_job_v2(job_id: str) -> JSONResponse:
    return await _cancel_job(job_id)


async def cancel_job_http(request: Request, job_id: str) -> JSONResponse:
    return await _cancel_job(job_id, request=request)


async def cancel_job_v2_http(request: Request, job_id: str) -> JSONResponse:
    return await _cancel_job(job_id, request=request)


async def _cancel_job(job_id: str, *, request: Optional[Request] = None) -> JSONResponse:
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_cancel")
    if tenant_error is not None:
        return tenant_error
    try:
        job = await _load_job_view(job_id)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    if not job:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="job not found",
            details={"job_id": job_id},
        )
    tenant_access_error = await _pilot_enforce_job_tenant(tenant, job, action="job_cancel", request=request)
    if tenant_access_error is not None:
        return tenant_access_error
    if not _uses_dispatch_authority():
        # Reclaim and cancellation can select the same job after its expired
        # lease is requeued. Both must publish through the same runtime lock.
        job = JOBS.setdefault(job_id, job)
    audit_response = await _record_pilot_audit(
        action="job_cancel",
        decision="accepted",
        tenant_id=tenant.tenant_id if tenant is not None else _job_tenant_id(job),
        job_id=job.id,
        request=request,
        details={"state": job.state},
    )
    if audit_response is not None:
        return audit_response
    try:
        await _request_cancel(job)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    # Phase 1.D: ``events_url`` is deliberately not passed to
    # ``JobBriefData`` so it stays unset; ``exclude_unset=True`` then
    # drops it from the wire, matching the legacy ``_api_envelope``
    # output that omitted it for cancel responses.
    return JSONResponse(
        JobEnvelope(
            schema="tp.orchestrator.job.v1",
            success=True,
            data=JobBriefData.model_validate({"id": job_id, "state": job.state}),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def job_events(
    request: Request,
    job_id: str,
) -> Response:
    return await _job_events(request, job_id)


async def job_events_v2(
    request: Request,
    job_id: str,
) -> Response:
    return await _job_events(request, job_id)


def _last_event_id_from_request(request: Request) -> Optional[int]:
    headers = getattr(request, "headers", None) or {}
    raw_value = headers.get("last-event-id")
    if raw_value is None or not str(raw_value).strip():
        return None
    normalized = str(raw_value).strip()
    if not normalized.isascii() or not normalized.isdecimal():
        raise ValueError("Last-Event-ID must be a non-negative integer")
    return int(normalized)


def _event_queue_seq(event_payload: Mapping[str, Any]) -> Optional[int]:
    raw_value = event_payload.get("id")
    if raw_value is None:
        return None
    if isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value > 0 else None
    if isinstance(raw_value, str):
        normalized = raw_value.strip()
        if normalized.isascii() and normalized.isdecimal():
            seq = int(normalized)
            return seq if seq > 0 else None
    return None


def _terminal_done_payload(job: Job) -> Dict[str, Any]:
    return {
        "id": job.id,
        "state": job.state,
        "exit_code": job.exit_code,
        "error": job.error,
        "artifacts": job.artifacts,
        "run_summary": job.run_summary or None,
    }


async def _committed_job_event_stream(
    request: Request,
    job: Job,
    event_store: JobEventStore,
    after_seq: Optional[int],
) -> AsyncGenerator[str, None]:
    """Poll committed events across hosts without trusting local notifications."""
    cursor = after_seq if after_seq is not None else 0
    terminal_confirmed = False
    if after_seq is None:
        yield _sse("state", {"id": job.id, "state": job.state, "progress": job.progress})
    last_beat = _now()
    while not await request.is_disconnected():
        try:
            # The bounded batch releases its connection before yielding to the
            # client. Local outbox/queue notifications never authorize a done.
            events = await event_store.replay_batch(job.id, after_seq=cursor)
            for event in events:
                if event.seq <= cursor:
                    continue
                if event.seq > cursor + 1:
                    yield f": replay-gap requested_after={cursor} first_available={event.seq}\n\n"
                cursor = event.seq
                yield _sse(event.event_type, event.payload, event_id=event.seq)
                if event.event_type == "done":
                    return
            if not events:
                if terminal_confirmed:
                    return
                record = await _load_job_record(job.id)
                if record is None:
                    return  # Retention removed this previously authorized job.
                if record.done_published_at is not None:
                    terminal_confirmed = True
                    # Retention can evict done after this stream opened. Drain
                    # once more after observing committed terminal state: done
                    # may have committed between the empty replay and this read.
                    continue
        except Exception:  # noqa: BLE001 - never synthesize terminal authority on replay failure
            LOGGER.debug("committed job event poll failed for %s", job.id, exc_info=True)
        now = _now()
        if now - last_beat > HEARTBEAT_SECONDS:
            yield _sse_heartbeat()
            last_beat = now
        await asyncio.sleep(1.0)


async def _job_events(
    request: Request,
    job_id: str,
) -> Response:
    tenant, tenant_error = await _pilot_tenant_from_request(request, action="job_events")
    if tenant_error is not None:
        return tenant_error
    try:
        job = await _load_job_view(job_id)
    except _JobRepositoryUnavailable:
        return _repository_unavailable_response()
    if not job:
        return _error_response(
            404,
            code="NOT_FOUND",
            message="job not found",
            details={"job_id": job_id},
        )
    tenant_access_error = await _pilot_enforce_job_tenant(tenant, job, action="job_events", request=request)
    if tenant_access_error is not None:
        return tenant_access_error
    # A synthesized ``done`` carries the persisted outcome; see _serialized_job_run_summary.
    annotate_job_failure(job)

    try:
        replay_after_seq = _last_event_id_from_request(request)
    except ValueError:
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="Last-Event-ID must be a non-negative integer",
            details={"field": "Last-Event-ID", "reason": "invalid_request"},
        )

    try:
        event_store = _job_event_store()
    except Exception:  # noqa: BLE001 - durable streams require a usable event store
        return _error_response(503, code="UNAVAILABLE", message="job event store unavailable", retriable=True)
    if getattr(event_store, "supports_live_replay", False):
        return StreamingResponse(
            _committed_job_event_stream(request, job, event_store, replay_after_seq),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    subscribers = EVENT_SUBSCRIBERS.setdefault(job_id, {})
    subscriber_id = uuid.uuid4().hex
    q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(
        maxsize=EVENT_QUEUE_MAXSIZE,
    )
    subscribers[subscriber_id] = q

    async def gen() -> AsyncGenerator[str, None]:
        last_replayed_seq = replay_after_seq
        replayed_any = False
        try:
            if replay_after_seq is not None:
                try:
                    async for stored_event in _job_event_store().events_since(job_id, after_seq=replay_after_seq):
                        replayed_any = True
                        last_replayed_seq = stored_event.seq
                        yield _sse(
                            stored_event.event_type,
                            stored_event.payload,
                            event_id=stored_event.seq,
                        )
                        if stored_event.event_type == "done":
                            return
                except Exception:  # noqa: BLE001 - fall back to live stream/synthetic terminal event
                    LOGGER.debug("job event-store replay skipped/failed for %s", job_id, exc_info=True)
            if replay_after_seq is None or not replayed_any:
                if replay_after_seq is not None:
                    last_replayed_seq = None
                yield _sse(
                    "state",
                    {
                        "id": job_id,
                        "state": job.state,
                        "progress": job.progress,
                    },
                )
            if job.done_published_at is not None:
                # The 'done' event has already been published to all subscribers.
                # For a late-connecting client, we can safely drain any queued
                # events (artifact, done, etc.) and synthesize if needed.
                while True:
                    try:
                        ev = q.get_nowait()
                        ev_seq = _event_queue_seq(ev)
                        if last_replayed_seq is not None and ev_seq is not None and ev_seq <= last_replayed_seq:
                            continue
                        yield _sse(ev["event"], ev["data"], event_id=ev_seq)
                        if ev["event"] == "done":
                            return
                    except asyncio.QueueEmpty:
                        break
                # No 'done' event was queued; generate a synthetic one from job state.
                yield _sse("done", _terminal_done_payload(job))
                return
            elif job.finished_at is not None:
                # Job processing finished (state is terminal) but done_published_at
                # is not set yet. This means artifact indexing and event publication
                # are still in progress. Wait for real events rather than synthesizing.
                pass  # Fall through to the normal event loop below

            last_beat = _now()
            while True:
                if await request.is_disconnected():
                    break

                # Keep intermediaries and native EventSource watchdogs alive.
                now = _now()
                if now - last_beat > HEARTBEAT_SECONDS:
                    yield _sse_heartbeat()
                    last_beat = now

                try:
                    ev = await asyncio.wait_for(q.get(), timeout=1.0)
                    ev_seq = _event_queue_seq(ev)
                    if last_replayed_seq is not None and ev_seq is not None and ev_seq <= last_replayed_seq:
                        continue
                    yield _sse(ev["event"], ev["data"], event_id=ev_seq)
                    if ev["event"] == "done":
                        break
                except asyncio.TimeoutError:
                    continue
        finally:
            subscribers_for_job = EVENT_SUBSCRIBERS.get(job_id)
            if subscribers_for_job is not None:
                subscribers_for_job.pop(subscriber_id, None)
                if not subscribers_for_job:
                    finished = job.finished_at is not None
                    cached = JOBS.get(job_id)
                    if cached is not None and cached.finished_at is not None:
                        finished = True
                    if not finished:
                        with suppress(Exception):
                            current = await _load_job_record(job_id)
                            finished = current is None or current.finished_at is not None
                    if finished:
                        EVENT_SUBSCRIBERS.pop(job_id, None)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


app.include_router(
    create_jobs_router(
        JobRouteHandlers(
            create_job_http=create_job_http,
            create_job_v2_http=create_job_v2_http,
            list_jobs=list_jobs_http,
            list_jobs_v2=list_jobs_v2_http,
            get_job=get_job_http,
            get_job_v2=get_job_v2_http,
            get_job_artifact=get_job_artifact_http,
            get_job_artifact_v2=get_job_artifact_v2_http,
            delete_job_artifacts=delete_job_artifacts_http,
            delete_job_artifacts_v2=delete_job_artifacts_v2_http,
            cancel_job=cancel_job_http,
            cancel_job_v2=cancel_job_v2_http,
            job_events=job_events,
            job_events_v2=job_events_v2,
            get_submission=get_submission_http,
            get_submission_v2=get_submission_v2_http,
        ),
        job_list_limit=JOB_LIST_LIMIT,
    )
)


# ---------------------------------------------------------------------------
# Broker-mediated dispatch (Phases 2.A–2.E).
#
# ``_create_job`` enqueues a ``JobEnqueueRequest`` onto the broker; the
# in-process ``WorkerRunner`` pool started in the FastAPI lifespan consumes
# leases and calls ``_orchestrator_job_executor``, which delegates to the
# existing ``_run_job``. Cancellation flows through ``broker.cancel`` and
# expired leases are reconciled into ``state=worker_lost`` by the periodic
# reclaim sweep. The legacy in-band ``asyncio.create_task(_run_job(...))``
# fallback was removed in Phase 2.E — broker dispatch is now the only
# execution path.
# ---------------------------------------------------------------------------


class _DispatchError(Exception):
    """Raised when ``_dispatch_job`` cannot safely hand the job off.

    ``_create_job`` catches this, rolls back the repository row and
    runtime cache entry, and emits a 503 so the caller can retry.
    Covers both the boot-time-misconfig case (broker construction
    raises) and the IO-failure case (``enqueue`` raises a
    non-``QueueBrokerError`` exception, where the write may have
    partially succeeded).
    """


async def _dispatch_job(job: "Job", argv: List[str], *, pipeline: str) -> None:
    """Hand the job off for execution via the broker.

    ``_create_job`` retains its admission control (concurrency cap +
    rate limit). The broker is the execution seam, not the admission
    seam: every job ``_dispatch_job`` sees has already passed
    admission and is recorded in the repository plus the runtime cache.

    Failure modes:

    - Broker construction failure (boot-time misconfig) →
      ``_DispatchError`` so ``_create_job`` fail-closes and the
      caller retries.
    - Broker rejects with ``QueueBrokerError`` (e.g. job_id
      collision, which is impossible inside ``_create_job`` since
      we just minted a fresh id, but defensive against future
      callers) → ``_DispatchError``. Surfaces as the same 503 the
      caller can retry.
    - Broker ``enqueue`` raises any other exception (e.g. Redis
      connection drop after the write hit the wire): the enqueue
      may have partially succeeded, so we cannot fall back to an
      in-band dispatch without risking duplicate execution. Raise
      ``_DispatchError`` and let ``_create_job`` roll back the JOBS
      entry.
    """
    try:
        broker = get_queue_broker()
    except Exception as exc:  # noqa: BLE001 - broker construction must fail closed
        LOGGER.exception("queue broker unavailable for job %s; failing closed", job.id)
        raise _DispatchError(str(exc)) from exc

    request = JobEnqueueRequest(
        job_id=job.id,
        argv=list(argv),
        api_version="v1",
        metadata={"pipeline": pipeline},
    )
    try:
        await broker.enqueue(request)
    except QueueBrokerError as exc:
        LOGGER.exception("broker rejected enqueue for job %s", job.id)
        raise _DispatchError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - broker IO failures must fail closed
        LOGGER.exception("broker enqueue raised for job %s; failing closed", job.id)
        raise _DispatchError(str(exc)) from exc


def _job_execution_service() -> JobExecutionService[Job]:
    """Bind API projection and SSE ports to the shared execution coordinator."""
    from transformation_portal.orchestrator.job_execution import (
        ExecutionSettings,
        JobExecutionRuntime,
        JobExecutionService,
    )

    return JobExecutionService(
        JobExecutionRuntime(
            load_job=_load_job_view,
            cache_job=_cache_runtime_job,
            repository=_job_repository,
            repository_unavailable=_JobRepositoryUnavailable,
            persist_fields=_persist_job_fields_best_effort,
            publish_event=_publish_event,
            now=_now,
            child_environment=_sanitized_child_env,
            owned_process_group=_owned_process_group_id,
            terminate_process=_terminate_process,
            redact_log=_redact_log_line,
            extract_progress=_extract_progress_percent,
            index_artifacts=_index_job_run_artifacts,
            refresh_summary=_refresh_job_run_summary,
            artifact_store=_artifact_store,
            operational_records=get_operational_record_store,
            flush_outbox=_flush_operational_outbox_best_effort,
            load_record=_load_job_record,
            job_from_record=_job_from_record,
            mirror_artifacts=_mirror_job_artifacts_to_store,
            persist_state=_persist_job_state,
            cleanup_jobs=_cleanup_expired_jobs,
            validate_paths=_revalidate_dispatch_paths,
            resolve_output_root=lambda value: _resolve_allowed_request_path(value, ALLOWED_OUTPUT_ROOTS),
            allow_legacy_commands=True,
            legacy_terminal_guard=lambda job: job.terminal_lock,
        ),
        ExecutionSettings(
            log_tail_limit=LOG_TAIL_LIMIT,
            log_batch_size=JOB_LOG_PERSIST_BATCH_SIZE,
            log_flush_interval=JOB_LOG_PERSIST_FLUSH_INTERVAL_SECONDS,
            progress_flush_interval=JOB_PROGRESS_PERSIST_FLUSH_INTERVAL_SECONDS,
            cancel_grace_seconds=CANCEL_GRACE_SECONDS,
        ),
    )


async def _orchestrator_job_executor(
    request: JobEnqueueRequest | DispatchLocator,
    cancellation_event: "asyncio.Event",
    *,
    pending_legacy_reclaims: Optional[Mapping[str, Optional[JobRecord]]] = None,
) -> int:
    """Compatibility entry point; execution belongs to JobExecutionService."""
    if (
        isinstance(request, JobEnqueueRequest)
        and pending_legacy_reclaims is not None
        and request.job_id in pending_legacy_reclaims
    ):
        LOGGER.info("worker released legacy job %s pending reclaim reconciliation", request.job_id)
        return 0
    return await _job_execution_service().execute(request, cancellation_event, run_job=_run_job)


async def _publish_cancellation_terminal(job: "Job") -> None:
    """Publish the terminal cancelled-done event for a pre-lease cancel.

    When ``_request_cancel`` runs
    before the worker has leased the job, the broker drops the queue
    entry silently. No worker will ever pick the job up to publish
    terminal events, so the orchestrator does it here. For jobs the
    worker has already leased, ``_run_job``'s finally-block remains
    the source of truth and this helper is a no-op.
    """
    async with job.terminal_lock:
        if job.finished_at is not None or job.done_published_at is not None:
            return
        exit_code = job.exit_code if job.exit_code is not None else 0
        await _publish_event(
            job.id,
            "done",
            {
                "id": job.id,
                "state": "canceled",
                "exit_code": exit_code,
                "error": job.error,
                "artifacts": job.artifacts,
                "run_summary": job.run_summary or None,
            },
        )
        now = _now()
        job.state = "canceled"
        job.exit_code = exit_code
        job.done_published_at = now
        job.finished_at = now
        await _persist_job_state(job)


async def _publish_worker_lost_terminal(
    job: "Job", *, reason_code: str, pending: Optional[Dict[str, Optional[JobRecord]]] = None
) -> bool:
    """Publish the terminal ``worker_lost`` event for a reclaimed lease.

    Phase 2.D: the broker-reclaim reconciler calls this when
    ``broker.reclaim_expired_leases`` surfaces a job whose worker
    fell behind on its heartbeat. The error envelope carries
    ``retriable=True`` so callers can distinguish a transient worker
    death from an executor-level failure.

    Idempotent: a job that already finished (e.g. the worker
    actually completed and called release after the reclaim window
    closed) collapses this to a no-op so the terminal event is not
    duplicated.
    """
    async with job.terminal_lock:
        if job.finished_at is not None or job.done_published_at is not None:
            if pending is not None:
                pending[job.id] = _record_from_job(job).copy()
            return False
        error = {
            "code": reason_code,
            "message": "Worker lease expired without heartbeat; job marked worker_lost.",
            "retriable": True,
        }
        await _publish_event(
            job.id,
            "done",
            {
                "id": job.id,
                "state": "worker_lost",
                "exit_code": job.exit_code,
                "error": error,
                "artifacts": job.artifacts,
                "run_summary": job.run_summary or None,
            },
        )
        now = _now()
        job.state = "worker_lost"
        job.error = error
        job.last_event_at = now
        job.done_published_at = now
        job.finished_at = now
        if pending is not None:
            # The runtime projection can be hydrated while the store write
            # awaits. Keep the exact already-published result for retries.
            pending[job.id] = _record_from_job(job).copy()
        await _persist_job_state(job)
        return True


async def _reclaim_sweep_once(
    broker: "QueueBroker", repository: Optional[JobRepository], *, pending: Optional[Dict[str, Optional[JobRecord]]] = None
) -> List[str]:
    """Return newly reclaimed IDs and retry pending legacy reconciliation."""
    if isinstance(broker, RedisLocatorQueueBroker):
        records = get_operational_record_store()
        expired = await records.expire_dispatches()
        with suppress(Exception):
            await broker.reclaim_expired_leases(now=await broker.server_time())
        with suppress(Exception):
            await _drain_operational_outbox(broker)
        for job_id in await records.generation_cleanup_candidates():
            try:
                await cleanup_terminal_generation(record_store=records, artifact_store=_artifact_store(), job_id=job_id)
            except Exception:
                LOGGER.exception("deferred attempt/staging cleanup failed for %s", job_id)
        return expired
    if pending is None:
        pending = {}
    try:
        now = await broker.server_time()
        reclaimed = await broker.reclaim_expired_leases(now=now)
    except Exception:  # noqa: BLE001 - sweep failures must not crash the loop
        LOGGER.exception("broker reclaim sweep failed")
        reclaimed = []
    for jid in reclaimed:
        pending.setdefault(jid, None)
    if repository is None:
        if reclaimed:
            LOGGER.warning("legacy reclaim is pending because the repository is unavailable")
        return list(reclaimed)
    for jid, completion in tuple(pending.items()):
        try:
            record = await repository.get(jid)
            if record is not None and record.finished_at is None and record.done_published_at is None:
                job = JOBS.get(jid)
                if job is None:
                    job = _job_from_record(completion if completion is not None else record)
                    JOBS[jid] = job
                if completion is not None:
                    async with job.terminal_lock:
                        # Retry only the final projection. Separate telemetry
                        # and cancellation writes may have advanced meanwhile.
                        await _persist_job_fields(
                            job,
                            state=completion.state,
                            progress=completion.progress,
                            started_at=completion.started_at,
                            finished_at=completion.finished_at,
                            done_published_at=completion.done_published_at,
                            exit_code=completion.exit_code,
                            run_summary=completion.run_summary,
                            error=completion.error,
                        )
                elif not await _publish_worker_lost_terminal(job, reason_code=WORKER_LOST_REASON_RECLAIMED, pending=pending):
                    # The local runner won publication. Check durable state
                    # again before retrying its recorded result.
                    continue
            # Missing rows and durable completion markers need no write.
            pending.pop(jid)
        except Exception:  # noqa: BLE001 - one job's failure must not block others
            LOGGER.exception("reclaim reconciliation pending for job %s", jid)
    return list(reclaimed)


async def _reclaim_sweep_loop(
    broker: "QueueBroker",
    repository: Optional[JobRepository],
    stop_event: "asyncio.Event",
    *,
    pending_legacy_reclaims: Dict[str, Optional[JobRecord]],
) -> None:
    """Periodic reconciler driven by ``_orchestrator_lifespan``.

    Sleeps ``RECLAIM_SWEEP_INTERVAL_SECONDS`` between sweeps; the
    ``stop_event`` short-circuits the wait so shutdown completes
    quickly. Exceptions inside the sweep are already swallowed by
    ``_reclaim_sweep_once`` (logged at ERROR), but the outer loop
    keeps an additional guard so a transient bug here cannot brick
    the lifespan task.
    """
    while not stop_event.is_set():
        try:
            await _reclaim_sweep_once(broker, repository, pending=pending_legacy_reclaims)
        except Exception:  # noqa: BLE001 - defense in depth; never crash the loop
            LOGGER.exception("reclaim sweep loop iteration raised")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=RECLAIM_SWEEP_INTERVAL_SECONDS)
        except asyncio.TimeoutError:
            pass


async def _run_job(job: Job, argv: List[str]) -> None:
    """Retain the legacy Python helper while sharing the production runner."""
    # Registered for the whole run, including the artifact finalisation that
    # follows the terminal state (see ``_job_artifacts_finalized``).
    _LOCAL_RUNNER_JOB_IDS[job.id] = _LOCAL_RUNNER_JOB_IDS.get(job.id, 0) + 1
    try:
        await _job_execution_service().run(job, argv)
    finally:
        remaining = _LOCAL_RUNNER_JOB_IDS.get(job.id, 0) - 1
        if remaining > 0:
            _LOCAL_RUNNER_JOB_IDS[job.id] = remaining
        else:
            _LOCAL_RUNNER_JOB_IDS.pop(job.id, None)


async def _create_distributed_job(
    *,
    payload: Dict[str, Any],
    pipeline: str,
    execution_args: Dict[str, Any],
    argv: List[str],
    trusted_output_dir: Optional[Path],
    pilot_tenant: Any,
    portal_actor: Any,
    request: Optional[Request],
    api_version: str,
    submission: Optional[SubmissionIdentity] = None,
) -> JSONResponse:
    from transformation_portal.orchestrator.execution_dispatch import prepare_dispatch_plan

    if submission is not None and (request is None or pilot_tenant is None):
        return _submission_provider_unavailable()

    if _execution_storage_readiness_issue() is not None:
        return _error_response(
            503, code="AUTH_CONFIGURATION_ERROR", message="protected shared execution storage is not configured"
        )

    if trusted_output_dir is None:
        try:
            trusted_output_dir = _resolve_allowed_request_path(
                str(execution_args.get("output_dir") or execution_args.get("outputDir") or ""), ALLOWED_OUTPUT_ROOTS
            )
        except ValueError:
            return _error_response(400, code="INVALID_ARGUMENT", message="an authorized output directory is required")
    if PILOT_MAX_ACTIVE_JOBS_PER_TENANT <= 0:
        return _error_response(
            503, code="AUTH_CONFIGURATION_ERROR", message="distributed admission configuration is incomplete"
        )
    tenant_id = pilot_tenant.tenant_id if pilot_tenant is not None else "default"
    jid = "job_" + uuid.uuid4().hex
    effective_request = {"pipeline": pipeline, "args": dict(execution_args), "tenant_id": tenant_id}
    if pipeline in MANAGED_PHOTOGRAPHY_PIPELINES:
        # Preview resolves optional manifests after the initial raw-path guard.
        # Reauthorize those normalized paths before preparation reads evidence.
        path_error = await _pilot_enforce_request_paths(pilot_tenant, effective_request, action="job_create", request=request)
        if path_error is not None:
            return path_error
    execution_bindings = None
    try:
        if pipeline == "lux-depth":
            from transformation_portal.orchestrator.artifact_store.generation import GenerationPublisher
            from transformation_portal.orchestrator.lux_depth_adapter import prepare_unified_dispatch
            from transformation_portal.portal.lux_depth_jobs import lux_depth_request, managed_lux_depth_readiness

            workflow = execution_args.get("workflow", "process")
            _enforce_job_readiness_preflight(pipeline, managed_lux_depth_readiness(workflow))
            unified = lux_depth_request(execution_args, tenant_id=tenant_id)
            prepared_unified = await asyncio.to_thread(
                prepare_unified_dispatch,
                unified,
                workflow=workflow,
                publisher=GenerationPublisher(artifact_store=_artifact_store(), record_store=get_operational_record_store()),
            )
            plan_bytes, execution_bindings = prepared_unified.plan_bytes, prepared_unified.bindings_bytes
        elif pipeline == "lux-depth-v6":
            from transformation_portal.orchestrator.artifact_store.generation import GenerationPublisher
            from transformation_portal.orchestrator.photography_v6_adapter import prepare_v6_dispatch
            from transformation_portal.portal.photography_v6_jobs import managed_v6_readiness, v6_request

            _enforce_job_readiness_preflight(pipeline, managed_v6_readiness())
            photography_v6 = v6_request(execution_args, tenant_id=tenant_id)
            prepared_v6 = await asyncio.to_thread(
                prepare_v6_dispatch,
                photography_v6,
                publisher=GenerationPublisher(artifact_store=_artifact_store(), record_store=get_operational_record_store()),
            )
            plan_bytes, execution_bindings = prepared_v6.plan_bytes, prepared_v6.bindings_bytes
        elif pipeline == "lux-depth-v5":
            from transformation_portal.orchestrator.artifact_store.generation import GenerationPublisher
            from transformation_portal.orchestrator.photography_adapter import prepare_photography_dispatch
            from transformation_portal.portal.photography_jobs import managed_photography_readiness, photography_request

            _enforce_job_readiness_preflight(pipeline, managed_photography_readiness())
            photography = photography_request(execution_args, tenant_id=tenant_id)
            prepared = await asyncio.to_thread(
                prepare_photography_dispatch,
                photography,
                publisher=GenerationPublisher(artifact_store=_artifact_store(), record_store=get_operational_record_store()),
            )
            plan_bytes, execution_bindings = prepared.plan_bytes, prepared.bindings_bytes
        else:
            plan_bytes = await asyncio.to_thread(prepare_dispatch_plan, effective_request, trusted_argv=argv)
    except Exception:
        LOGGER.exception("canonical dispatch preparation failed")
        return _error_response(
            400,
            code="INVALID_ARGUMENT",
            message="execution plan could not be prepared",
            details={"field": "payload", "reason": "execution_plan_invalid"},
        )
    audit_response = await _record_pilot_audit(
        action="job_create",
        decision="prepared" if submission is not None else "accepted",
        tenant_id=tenant_id,
        job_id=None if submission is not None else jid,
        actor=portal_actor,
        request=request,
        details={"pipeline": pipeline},
    )
    if audit_response is not None:
        return audit_response
    job = Job(id=jid, created_at=_now(), request=payload, effective_request=effective_request)
    # Workers share authorized roots; no output exists before successful admission.
    attempt_root = trusted_output_dir / ".tp-attempts" / f"{jid}-{uuid.uuid4().hex}"
    admission_options: Dict[str, Any] = {}
    if execution_bindings is not None:
        admission_options["execution_bindings"] = execution_bindings
    if submission is not None:
        admission_options["submission"] = submission
    try:
        locator = await get_operational_record_store().admit(
            _record_from_job(job),
            plan_bytes,
            tenant_id=tenant_id,
            output_root=str(attempt_root),
            requested_output_root=str(trusted_output_dir),
            global_limit=MAX_CONCURRENT_JOBS,
            tenant_limit=PILOT_MAX_ACTIVE_JOBS_PER_TENANT,
            upload_read_base=REPO_ROOT,
            **admission_options,
        )
        if submission is not None:
            receipt = await get_operational_record_store().submission_receipt(
                tenant_id, submission.owner_sha256, submission.key
            )
            if receipt is None or receipt.job_id != locator.job_id:
                return _repository_unavailable_response()
            if locator.job_id == jid:
                _cache_runtime_job(job)
            with suppress(Exception):
                await _flush_operational_outbox_best_effort()
            return await _submission_response(receipt, pilot_tenant, request, api_version, as_lookup=False)
    except SubmissionConflict:
        return _submission_conflict_response()
    except AdmissionRejected as exc:
        tenant_limited = exc.scope != "global"
        limit = PILOT_MAX_ACTIVE_JOBS_PER_TENANT if tenant_limited else MAX_CONCURRENT_JOBS
        details = {"active_jobs": limit, "max_active_jobs" if tenant_limited else "max_concurrent_jobs": limit}
        return _error_response(
            429,
            code="RATE_LIMITED",
            message=(
                "too many active jobs for tenant; try again later"
                if tenant_limited
                else "too many active jobs; try again later"
            ),
            details=details,
            headers=_rate_limit_response_headers(
                limit=limit,
                remaining=0,
                retry_after=JOB_ADMISSION_RETRY_AFTER_SECONDS,
                reset_epoch=int(_now()) + JOB_ADMISSION_RETRY_AFTER_SECONDS,
            ),
        )
    except Exception:
        LOGGER.exception("atomic job admission failed for %s", jid)
        return _repository_unavailable_response()
    _cache_runtime_job(job)
    # A committed admission is durable even when Redis is temporarily unavailable.
    # The outbox reconciler retries its exact locator; clients get the admitted id.
    with suppress(Exception):
        await _flush_operational_outbox_best_effort()
    return JSONResponse(
        JobEnvelope(
            schema="tp.orchestrator.job.v1",
            success=True,
            data=JobBriefData(id=jid, state="queued", events_url=_job_events_url(jid, api_version=api_version)),
            error=None,
        ).model_dump(mode="json", by_alias=True, exclude_unset=True)
    )


async def _drain_operational_outbox(broker: QueueBroker) -> None:
    records = get_operational_record_store()
    for outbox_id, job_id, kind, data in await records.pending_outbox():
        if kind == "dispatch":
            locator = DispatchLocator(**data)
            await broker.enqueue(locator)
        elif kind == "event":
            payload = {"event": data["event_type"], "data": data["payload"], "id": data["seq"]}
            for queue in list(EVENT_SUBSCRIBERS.get(job_id, {}).values()):
                if queue.full():
                    with suppress(asyncio.QueueEmpty):
                        queue.get_nowait()
                with suppress(asyncio.QueueFull):
                    queue.put_nowait(deepcopy(payload))
        await records.acknowledge_outbox(outbox_id)
    # Redis may have lost acknowledged queued deliveries after a restart.
    for locator in await records.queued_dispatches():
        await broker.enqueue(locator)


async def _get_committed_artifact(job: Job, relative_path: str, *, tenant: Any, request: Optional[Request]) -> Response:
    try:
        records = get_operational_record_store()
        locator = await records.get_locator(job.id)
        manifest = None if locator is None else await records.committed_manifest(job.id, locator.tenant_id)
        item = next((entry for entry in (manifest or {}).get("files", []) if entry["path"] == relative_path), None)
        if item is None:
            return _error_response(
                404, code="NOT_FOUND", message="artifact not found", details={"job_id": job.id, "path": relative_path}
            )
        audit_response = await _record_pilot_audit(
            action="artifact_fetch",
            decision="accepted",
            tenant_id=tenant.tenant_id if tenant is not None else _job_tenant_id(job),
            job_id=job.id,
            request=request,
            details={"path": relative_path},
        )
        if audit_response is not None:
            return audit_response
        store = _artifact_store()
        headers = _artifact_response_headers_for_relative_path(relative_path)
        if store.backend == "s3" and not _artifact_stream_requested(request):
            url = await store.presign_get(
                job.id,
                item["storage_path"],
                expires_seconds=ARTIFACT_PRESIGN_EXPIRES_SECONDS,
                content_type=item["content_type"],
                content_disposition=headers.get("Content-Disposition"),
                cache_control="no-store",
            )
            if not url:
                raise ArtifactStoreError("presign unavailable")
            return RedirectResponse(
                url=url, status_code=307, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
            )
        stream = await store.open_bytes(job.id, item["storage_path"])
        return StreamingResponse(stream, media_type=item["content_type"], headers=headers)
    except Exception:
        LOGGER.exception("committed artifact lookup failed for %s", job.id)
        return _error_response(
            503,
            code="ARTIFACT_STORE_UNAVAILABLE",
            message="artifact store unavailable",
            details={"job_id": job.id},
            retriable=True,
        )


async def _flush_operational_outbox_best_effort() -> None:
    try:
        await _drain_operational_outbox(get_queue_broker())
    except Exception:
        LOGGER.exception("committed operational outbox delivery deferred until service recovery")


def _execution_policy() -> ExecutionPolicy:
    """Share worker authorization while retaining app configuration overrides."""
    from transformation_portal.orchestrator.execution_policy import ExecutionPolicy

    return ExecutionPolicy(
        repo_root=REPO_ROOT,
        input_roots=tuple(ALLOWED_INPUT_ROOTS),
        output_roots=tuple(ALLOWED_OUTPUT_ROOTS),
        fastvlm_roots=tuple(FASTVLM_RUNTIME_ALLOWED_ROOTS),
        sam2_roots=tuple(MANAGED_SAM2_TRUSTED_ROOTS),
        caption_roles=frozenset(ALLOWED_VLM_CAPTIONING_MODEL_ROLES),
        fastvlm_runtime_root=default_fastvlm_runtime_root(),
        pilot_enabled=PILOT_CONTROL_PLANE_ENABLED,
        allowed_tenants=frozenset(PILOT_ALLOWED_TENANTS),
        allowed_pipelines=frozenset(PILOT_ALLOWED_PIPELINES),
        manager=_pilot_tenant_manager() if PILOT_CONTROL_PLANE_ENABLED else None,
    )


def _revalidate_dispatch_paths(
    locator: DispatchLocator, plan_bytes: bytes, output_root: Path, *, execution_bindings: bytes | None = None
) -> None:
    """Recheck the same worker policy used by the standalone execution service."""
    _execution_policy().validate_dispatch_paths(locator, plan_bytes, output_root, execution_bindings=execution_bindings)


app.include_router(create_photographic_review_router(AppReviewAccess(sys.modules[__name__]).runtime()))
