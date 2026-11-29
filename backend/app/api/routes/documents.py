from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Path, Request, Response, UploadFile, status

from app.api.deps import SettingsDep, require_feature_access
from app.schemas.documents import (
    DOCUMENT_ID_PATTERN,
    SUBJECT_PATTERN,
    DocumentErrorResponse,
    DocumentListResponse,
    DocumentResponse,
)
from app.services.documents.ingestion import DocumentRecord, IngestionService
from app.services.documents.validation import read_limited

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(require_feature_access("documents"))],
)

_ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": DocumentErrorResponse} for code in (404, 409, 413, 415, 422, 503)
}


def get_ingestion(request: Request) -> IngestionService:
    return request.app.state.ingestion


IngestionDep = Annotated[IngestionService, Depends(get_ingestion)]


def _to_response(record: DocumentRecord) -> DocumentResponse:
    return DocumentResponse(**record.__dict__)


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentResponse,
    responses=_ERRORS,
)
async def upload_document(
    settings: SettingsDep,
    ingestion: IngestionDep,
    file: Annotated[UploadFile, File(description="A text-based PDF.")],
    subject: Annotated[str | None, Form(pattern=SUBJECT_PATTERN)] = None,
    title: Annotated[str | None, Form(min_length=1, max_length=200)] = None,
) -> DocumentResponse:
    try:
        data = await read_limited(file, settings.max_upload_bytes)
    finally:
        await file.close()
    record = await ingestion.ingest(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
        subject=subject.strip().lower() if subject else None,
        title=" ".join(title.split()) if title else None,
    )
    return _to_response(record)


@router.get("", response_model=DocumentListResponse)
async def list_documents(ingestion: IngestionDep) -> DocumentListResponse:
    return DocumentListResponse(
        documents=[_to_response(r) for r in await ingestion.list_documents()]
    )


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={404: {"model": DocumentErrorResponse}},
)
async def delete_document(
    ingestion: IngestionDep,
    document_id: Annotated[str, Path(pattern=DOCUMENT_ID_PATTERN)],
) -> Response:
    await ingestion.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
