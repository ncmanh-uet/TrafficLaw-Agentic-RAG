"""Delivery boundary. Direct delivery owns the open request until settlement."""
from typing import Protocol

from .run_models import ExecutionClaim, RunSnapshot
from .run_executor import RunExecutor


class Dispatcher(Protocol):
    async def cancel(self, owner_id: str, run_id: str) -> RunSnapshot: ...
    async def reserve(self, owner_id: str, run_id: str) -> ExecutionClaim: ...
    async def execute_claim(self, claim: ExecutionClaim) -> RunSnapshot: ...


class DirectDispatcher:
    def __init__(self, executor: RunExecutor):
        self.executor = executor

    async def cancel(self, owner_id: str, run_id: str) -> RunSnapshot:
        return await self.executor.cancel(owner_id, run_id)

    async def reserve(self, owner_id: str, run_id: str) -> ExecutionClaim:
        return await self.executor.reserve(owner_id, run_id)

    async def execute_claim(self, claim: ExecutionClaim) -> RunSnapshot:
        return await self.executor.execute_claim(claim)
