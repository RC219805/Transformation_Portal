"""Atomically publish local retrieval exports."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_text_atomic(path: str | Path, content: str) -> None:
    """Replace the destination only after writing and closing a complete file."""
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write(content)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
