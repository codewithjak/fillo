import shutil

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from app.agent.cleanup import CleanupConflict, delete_source_data
from app.config import settings
from app.ingestion.service import SourcePathError, register_source_root, resolve_allowed_source_root
from app.ingestion.uploads import MAX_UPLOAD_BYTES, UploadError, persist_upload
from app.schema.index import DeletionResult, DocOutput, SourceInput
from app.security import require_api_key

router = APIRouter(
    prefix="/api/v1/sources",
    tags=["fillo"],
    dependencies=[Depends(require_api_key)],
)

@router.post("", response_model=DocOutput, status_code=status.HTTP_202_ACCEPTED)
async def create_source(body: SourceInput, request: Request) -> DocOutput:
    try:
        root = resolve_allowed_source_root(body.path)
        result = await register_source_root(root, request.app.state.schedule_job)
    except SourcePathError as e:
        raise HTTPException(e.status_code, e.detail) from e
    return DocOutput(**result)


@router.post("/uploads", response_model=DocOutput, status_code=status.HTTP_202_ACCEPTED)
async def upload_source(
    request: Request,
    filename: str = Query(min_length=1, max_length=255),
) -> DocOutput:
    """Accept one raw document body and enqueue it for the existing readers.

    Chatbot clients send the bytes as the request body and pass the original name
    in the filename query parameter; multipart parsing is intentionally avoided.
    """
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Upload exceeds the configured size limit")
        except ValueError as exc:
            raise HTTPException(400, "Invalid Content-Length header") from exc

    try:
        upload_dir = await persist_upload(
            filename,
            request.stream(),
            root=settings.upload_root,
        )
    except UploadError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc

    try:
        registered = await register_source_root(
            upload_dir,
            request.app.state.schedule_job,
            metadata={"origin_kind": "chatbot_upload"},
        )
    except SourcePathError as exc:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(exc.status_code, exc.detail) from exc
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    return DocOutput(**registered)


@router.delete("/{source_id}", response_model=DeletionResult)
async def delete_source(source_id: str) -> DeletionResult:
    try:
        deleted = await delete_source_data(source_id)
    except CleanupConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Source not found")
    return DeletionResult(
        resource_id=source_id,
        resource_type="source",
        deleted=True,
        details=(
            "Extracted pages, file and job records, Fillo-managed source bytes, "
            "and persisted runs that cited this source were deleted. Original "
            "files in a selected local folder were preserved."
        ),
    )
