"""Descriptor-anchored allocation for a single accepted Portal input."""

from __future__ import annotations

import hashlib
import os
import stat
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from transformation_portal.ingest.canonical_json import dumps_json
from transformation_portal.orchestrator.artifact_store._filesystem import open_directory, pin_creatable_directory

_BINDING_NAME = ".tp-output-request"


class OutputDirectoryConflict(ValueError):
    """A request ID already belongs to another output allocation intent."""


def _require_directory_owner(descriptor: int) -> None:
    metadata = os.fstat(descriptor)
    if metadata.st_uid != os.geteuid() or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise PermissionError("Output directory must be owned by the service user and protected from other writers")


def _open_private_child(parent: int, name: str) -> int:
    with suppress(FileExistsError):
        os.mkdir(name, mode=0o700, dir_fd=parent)
    descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        _require_directory_owner(descriptor)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _read_binding(directory: int, expected: bytes) -> None:
    descriptor = os.open(_BINDING_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            raise PermissionError("Output allocation has an invalid binding")
        if stream.read(len(expected) + 1) != expected:
            raise OutputDirectoryConflict("Output directory request ID already belongs to another input or pipeline")


def _bind_request(directory: int, expected: bytes) -> None:
    try:
        _read_binding(directory, expected)
    except FileNotFoundError:
        # Publish only complete bindings. Concurrent contenders and retries
        # observe the one atomically installed value before creating outputs.
        temporary = ".tp-output-request-" + uuid4().hex
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(expected)
            with suppress(FileExistsError):
                os.link(temporary, _BINDING_NAME, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        finally:
            os.unlink(temporary, dir_fd=directory)
        _read_binding(directory, expected)


def allocate_output_directory(output: Path, *, input_dir: Path, owner: str) -> None:
    """Create an empty, request-owned output leaf under the validated output root."""
    intent = dumps_json([owner, str(input_dir), output.name], ensure_ascii=True).encode("ascii")
    binding = hashlib.sha256(intent).hexdigest().encode("ascii")
    root_fd = pin_creatable_directory(output.parent.parent)
    try:
        _require_directory_owner(root_fd)
        request_fd = _open_private_child(root_fd, output.parent.name)
        try:
            _bind_request(request_fd, binding)
            output_fd = _open_private_child(request_fd, output.name)
            try:
                current_fd = open_directory(output)
                try:
                    if not os.path.samestat(os.fstat(output_fd), os.fstat(current_fd)):
                        raise OSError("Allocated output directory moved")
                finally:
                    os.close(current_fd)
            finally:
                os.close(output_fd)
        finally:
            os.close(request_fd)
    finally:
        os.close(root_fd)
