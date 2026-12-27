from fastapi import APIRouter, Depends, Query, Response

from Sources.application.run_models import ConversationPage, MessagePage, ConversationSnapshot, Identity, RunSnapshot
from Sources.application.run_repository import RunRepository
from .dependencies import get_dispatcher, get_current_identity, get_idempotency_key, get_repository
from .schemas import ExecuteBody, ConversationCreate, ConversationRename, ERROR_RESPONSES, RunCreate

router = APIRouter(responses=ERROR_RESPONSES)


@router.get("/conversations", response_model=ConversationPage)
async def list_conversations(limit: int = Query(20, ge=1, le=50), cursor: str | None = None,
                             identity: Identity = Depends(get_current_identity),
                             repository: RunRepository = Depends(get_repository)):
    return await repository.list_conversations(identity.user_id, limit, cursor)


@router.get("/conversations/{conversation_id}", response_model=ConversationSnapshot)
async def get_conversation(conversation_id: str, identity: Identity = Depends(get_current_identity),
                           repository: RunRepository = Depends(get_repository)):
    return await repository.get_conversation(identity.user_id, conversation_id)


@router.patch("/conversations/{conversation_id}", response_model=ConversationSnapshot)
async def rename_conversation(conversation_id: str, body: ConversationRename,
                              identity: Identity = Depends(get_current_identity),
                              repository: RunRepository = Depends(get_repository)):
    return await repository.rename_conversation(identity.user_id, conversation_id, body.title)


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, identity: Identity = Depends(get_current_identity),
                              repository: RunRepository = Depends(get_repository)):
    await repository.delete_conversation(identity.user_id, conversation_id)
    return Response(status_code=204)


@router.get("/conversations/{conversation_id}/messages", response_model=MessagePage)
async def list_messages(conversation_id: str, limit: int = Query(20, ge=1, le=50), cursor: str | None = None,
                        identity: Identity = Depends(get_current_identity),
                        repository: RunRepository = Depends(get_repository)):
    return await repository.list_messages(identity.user_id, conversation_id, limit, cursor)


@router.post("/conversations", status_code=201, response_model=ConversationSnapshot)
async def create_conversation(body: ConversationCreate,
                              identity: Identity = Depends(get_current_identity),
                              repository: RunRepository = Depends(get_repository)):
    return await repository.create_conversation(identity.user_id, body.title)


@router.post("/conversations/{conversation_id}/runs", status_code=202, response_model=RunSnapshot)
async def create_run(conversation_id: str, body: RunCreate, response: Response,
                     key: str = Depends(get_idempotency_key),
                     identity: Identity = Depends(get_current_identity),
                     repository: RunRepository = Depends(get_repository)):
    run = await repository.create_run(identity.user_id, conversation_id, body.content, key)
    response.headers["Location"] = f"/api/v1/runs/{run.id}"
    return run


@router.get("/runs/{run_id}", response_model=RunSnapshot)
async def get_run(run_id: str, identity: Identity = Depends(get_current_identity),
                  repository: RunRepository = Depends(get_repository)):
    return await repository.get_run(identity.user_id, run_id)


@router.post("/runs/{run_id}/cancel", response_model=RunSnapshot)
async def cancel_run(run_id: str, body: ExecuteBody, identity: Identity = Depends(get_current_identity),
                     dispatcher=Depends(get_dispatcher)):
    return await dispatcher.cancel(identity.user_id, run_id)


@router.post("/runs/{run_id}/retry", status_code=202, response_model=RunSnapshot)
async def retry_run(run_id: str, body: ExecuteBody, response: Response,
                    key: str = Depends(get_idempotency_key),
                    identity: Identity = Depends(get_current_identity),
                    repository: RunRepository = Depends(get_repository)):
    run = await repository.retry_run(identity.user_id, run_id, key)
    response.headers["Location"] = f"/api/v1/runs/{run.id}"
    return run
