"""Bounded raw-body upload persistence for chatbot clients."""

import re
import shutil
import uuid
from collections.abc import AsyncIterable
from pathlib import Path

from app.ingestion.scanner import SUPPORTED

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class UploadError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def safe_upload_filename(filename: str) -> str:
    leaf = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    suffix = Path(leaf).suffix.lower()
    if suffix not in SUPPORTED:
        raise UploadError(415, "Unsupported file type; upload PDF, DOCX, TXT, or a supported image")
    stem = Path(leaf).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")[:80]
    return f"{stem or 'upload'}{suffix}"


async def persist_upload(
    filename: str,
    chunks: AsyncIterable[bytes],
    *,
    root: Path,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> Path:
    """Write an upload below a generated directory, enforcing an actual byte cap."""
    safe_name = safe_upload_filename(filename)
    upload_dir = root.expanduser().resolve() / uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=False)
    destination = upload_dir / safe_name
    temporary = upload_dir / f".{safe_name}.uploading"
    total = 0
    try:
        handle = temporary.open("wb")
        try:
            async for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise UploadError(413, f"Upload exceeds the {max_bytes}-byte limit")
                handle.write(chunk)
        finally:
            handle.close()
        if total == 0:
            raise UploadError(400, "Upload is empty")
        temporary.replace(destination)
        return upload_dir
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
