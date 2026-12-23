"""Compatibility tests for callers that still inspect annotation metadata."""

from tributo.util.annotations import (
    DeveloperAPI,
    PublicAPI,
    get_stability,
    is_public_api,
)


def test_legacy_annotation_retains_runtime_metadata() -> None:
    @PublicAPI(stability="beta")
    class Public:
        pass

    assert is_public_api(Public)
    assert get_stability(Public) == "beta"


def test_developer_annotation_remains_internal() -> None:
    @DeveloperAPI
    class Internal:
        pass

    assert not is_public_api(Internal)
