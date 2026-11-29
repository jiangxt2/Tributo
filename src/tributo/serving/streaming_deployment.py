"""Base class for custom SSE streaming inference services."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from typing import Any

from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from tributo._common.reporting.session import (
    active_session,
    bootstrap_producer,
    capture_reporting_context,
    reporting_context,
)
from tributo.serving.observability import InferenceContext
from tributo.util.annotations import PublicAPI

logger = logging.getLogger(__name__)


class _ClosingStreamingResponse(StreamingResponse):
    """The ASGI response owns closing its iterator, including failed sends."""

    def __init__(
        self,
        content: AsyncGenerator[str, None],
        finalize: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(content, **kwargs)
        self._stream = content
        self._finalize = finalize

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        import anyio

        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._stream.aclose()
                finally:
                    self._finalize()


@PublicAPI(stability="alpha")
class StreamingInferenceService(ABC):
    """Streaming inference service base class.

    Not directly decorated with ``@serve.deployment``; concrete subclasses apply the decorator.
    Provides common logic such as SSE response wrapping, connection lifecycle management,
    and error handling.
    """

    def __init__(self) -> None:
        """Initialize streaming inference service."""
        bootstrap_producer()
        self._model_loaded = False

    @abstractmethod
    async def _generate_stream(
        self, input_data: dict[str, Any]
    ) -> AsyncGenerator[str, None]:
        """Generate streaming response, must be implemented by subclasses.

        Args:
            input_data: Parsed request data.

        Yields:
            JSON formatted data chunks (without SSE prefix).
        """

    async def __call__(self, request: Request) -> StreamingResponse:
        """Handle streaming without treating response construction as completion."""
        context = InferenceContext.from_http(request)
        snapshot = capture_reporting_context()
        began = time.monotonic()
        finished = False

        def finish(status: str, phase: str = "request") -> None:
            nonlocal finished
            if finished:
                return
            finished = True
            if active_session() is not None:
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    logger.info(
                        "Serving stream finished",
                        extra={
                            "event": "tributo.serving.stream.finished",
                            "phase": phase,
                            "status": status,
                            "request_id": context.request_id,
                            "trace_id": context.trace_id,
                            "duration_ms": (time.monotonic() - began) * 1000,
                        },
                    )

        try:
            data = await request.json()
        except Exception:
            finish("invalid_argument")
            return StreamingResponse(
                iter(['data: {"error": "Invalid JSON"}\n\n']),
                media_type="text/event-stream",
                status_code=400,
            )

        async def event_generator() -> AsyncGenerator[str, None]:
            status = "cancelled"
            stream: AsyncGenerator[str, None] | None = None
            with reporting_context(
                snapshot, request_id=context.request_id, trace_id=context.trace_id
            ):
                if active_session() is not None:
                    logger.debug(
                        "Serving stream started",
                        extra={
                            "event": "tributo.serving.stream.started",
                            "phase": "stream",
                            "request_id": context.request_id,
                            "trace_id": context.trace_id,
                        },
                    )
            try:
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    stream = self._generate_stream(data)
                while True:
                    try:
                        with reporting_context(
                            snapshot,
                            request_id=context.request_id,
                            trace_id=context.trace_id,
                        ):
                            chunk = await anext(stream)
                    except StopAsyncIteration:
                        break
                    # No ContextVar token survives a yield to ASGI's send task.
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"
                status = "succeeded"
            except asyncio.CancelledError:
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    logger.info("Client disconnected, cleaning up...")
                raise
            except Exception as e:
                status = "failed"
                with reporting_context(
                    snapshot, request_id=context.request_id, trace_id=context.trace_id
                ):
                    logger.error("Streaming error: %s", e, exc_info=True)
                yield f"data: {json.dumps({'error': str(e)})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                try:
                    if stream is not None:
                        with reporting_context(
                            snapshot,
                            request_id=context.request_id,
                            trace_id=context.trace_id,
                        ):
                            await stream.aclose()
                except (Exception, asyncio.CancelledError):
                    with reporting_context(
                        snapshot,
                        request_id=context.request_id,
                        trace_id=context.trace_id,
                    ):
                        logger.warning("Stream cleanup failed", exc_info=True)
                finally:
                    finish(status, "stream")

        return _ClosingStreamingResponse(
            event_generator(),
            lambda: finish("cancelled", "stream"),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def health(self) -> dict[str, Any]:
        """Health check."""
        return {
            "status": "healthy" if self._model_loaded else "unhealthy",
            "model_loaded": self._model_loaded,
        }
