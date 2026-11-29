from fastapi import APIRouter

from app.api.deps import SettingsDep
from app.schemas.system import ModelsResponse
from app.services.chat_service import describe_providers

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse)
async def list_models(settings: SettingsDep) -> ModelsResponse:
    return ModelsResponse(
        default_provider=settings.default_llm_provider,
        providers=describe_providers(settings),
    )
