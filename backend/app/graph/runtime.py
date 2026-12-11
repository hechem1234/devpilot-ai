
from contextlib import AsyncExitStack

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.core.config import settings
from app.graph.workflow import build_workflow


class WorkflowRuntime:
    def __init__(self):
        self.graph = None
        self._stack = None

    async def start(self):
        if self.graph is not None:
            return

        stack = AsyncExitStack()

        try:
            checkpointer = await stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(
                    settings.CHECKPOINT_DB_PATH
                )
            )

            self.graph = build_workflow(
                checkpointer=checkpointer
            )
            self._stack = stack

        except Exception:
            await stack.aclose()
            raise

    async def stop(self):
        if self._stack is not None:
            await self._stack.aclose()

        self._stack = None
        self.graph = None


workflow_runtime = WorkflowRuntime()
