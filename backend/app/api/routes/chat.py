from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import get_provider_registry, require_chat_test_access
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.system import ErrorResponse
from app.services.chat_service import run_test_chat
from app.services.llm import ProviderRegistry

router = APIRouter(prefix="/chat", tags=["chat"])

_ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (502, 503, 504)
}


@router.post(
    "/test",
    response_model=ChatResponse,
    responses=_ERRORS,
    dependencies=[Depends(require_chat_test_access)],
)
async def chat_test(
    request: ChatRequest,
    registry: Annotated[ProviderRegistry, Depends(get_provider_registry)],
) -> ChatResponse:
    return await run_test_chat(request, registry)
