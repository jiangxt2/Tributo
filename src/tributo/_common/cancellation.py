"""Cancellation classification for Ray execution."""

import asyncio
import concurrent.futures

from ray.exceptions import RayTaskError, TaskCancelledError


def _is_cancellation(error: BaseException) -> bool:
    """Recognize real local or Ray cancellation exceptions, including wrappers."""
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    cancellation_types = (
        asyncio.CancelledError,
        concurrent.futures.CancelledError,
        TaskCancelledError,
    )
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, cancellation_types):
            return True
        # Only explicit exception chaining represents wrapper intent. Implicit
        # ``__context__`` merely records that a different exception was raised
        # while handling another one and must not turn that new failure into a
        # cancellation.
        candidates: list[object] = [current.__cause__]
        if isinstance(current, RayTaskError):
            candidates.append(current.cause)
        pending.extend(
            candidate
            for candidate in candidates
            if isinstance(candidate, BaseException)
        )
    return False
