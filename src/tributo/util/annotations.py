"""Mark public APIs and developer extension points.

The public API reference includes symbols marked with ``@PublicAPI``.
Document supported behavior and compatibility commitments in the relevant API
or task guide. Existing callers can still read legacy annotation metadata.

Usage::

    from tributo.util.annotations import PublicAPI, DeveloperAPI

    @PublicAPI
    def public_func():
        ...

    @DeveloperAPI
    def _internal_func():
        ...

Legacy metadata lookup::

    from tributo.util.annotations import get_stability
    metadata = get_stability(public_func)
"""

from __future__ import annotations

import types
from typing import Any, Callable, Optional, TypeVar, Union, overload

_CallableOrClass = TypeVar("_CallableOrClass", bound=Union[Callable[..., Any], type])

_STABILITY_ATTR = "_tributo_stability"


class Stability:
    """Historical annotation values retained for existing callers."""

    STABLE: str = "stable"
    BETA: str = "beta"
    ALPHA: str = "alpha"


@overload
def PublicAPI(stability: str) -> Callable[[_CallableOrClass], _CallableOrClass]: ...
@overload
def PublicAPI(stability: _CallableOrClass) -> _CallableOrClass: ...
def PublicAPI(
    stability: str | _CallableOrClass = Stability.BETA,
) -> _CallableOrClass | Callable[[_CallableOrClass], _CallableOrClass]:
    """Mark a function, class, or method as part of the Tributo public API.

    Can be used with or without parentheses::

        @PublicAPI()
        def foo(): ...

        @PublicAPI
        def bar(): ...

    Args:
        stability: Optional legacy metadata. Existing calls accept
            ``Stability.STABLE``, ``Stability.BETA``, and ``Stability.ALPHA``.
            With no explicit value, the metadata remains ``Stability.BETA``.

    Returns:
        A decorator that marks the object as public, or the marked object
        when used without parentheses.
    """
    # Support @PublicAPI without parentheses.
    if callable(stability):
        setattr(stability, _STABILITY_ATTR, Stability.BETA)
        return stability

    if stability not in (Stability.STABLE, Stability.BETA, Stability.ALPHA):
        raise ValueError(
            f"Invalid stability '{stability}'. "
            f"Expected one of: {Stability.STABLE!r}, {Stability.BETA!r}, {Stability.ALPHA!r}"
        )

    def _decorator(obj: _CallableOrClass) -> _CallableOrClass:
        setattr(obj, _STABILITY_ATTR, stability)
        return obj

    return _decorator


def DeveloperAPI(obj: _CallableOrClass) -> _CallableOrClass:
    """Mark a function, class, or method as a developer-facing (internal) API.

    The public compatibility commitments apply to the documented consumer APIs.
    Developer APIs may change between patch releases.

    Args:
        obj: A function, class, or method to mark as developer API.

    Returns:
        The same *obj*, tagged with ``_tributo_stability = "developer"``.
    """
    setattr(obj, _STABILITY_ATTR, "developer")
    return obj


def get_stability(obj: Any) -> Optional[str]:
    """Return the legacy annotation metadata of *obj*, or ``None`` if unannotated.

    Handles classes, functions, and bound methods.  For bound methods
    the attribute is read from the underlying ``__func__``.

    Args:
        obj: A class, function, or bound method.

    Returns:
        ``"stable"``, ``"beta"``, ``"alpha"``, ``"developer"``, or ``None``.
    """
    # Unwrap bound methods to access decorator-set attributes on __func__.
    if isinstance(obj, types.MethodType):
        obj = obj.__func__

    cls = obj if isinstance(obj, type) else type(obj)
    level: Optional[str] = getattr(cls, _STABILITY_ATTR, None)
    if level is None and not isinstance(obj, type):
        level = getattr(obj, _STABILITY_ATTR, None)
    return level


def is_public_api(obj: Any) -> bool:
    """Return ``True`` if *obj* carries a public API annotation.

    Args:
        obj: A class, function, or bound method to check.

    Returns:
        ``True`` if *obj* is annotated as ``stable``, ``beta``, or ``alpha``.
    """
    level = get_stability(obj)
    return level is not None and level != "developer"
