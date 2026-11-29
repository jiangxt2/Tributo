"""Engine-neutral write modes."""

from enum import Enum

from tributo.util.annotations import PublicAPI


@PublicAPI(stability="stable")
class WriteMode(Enum):
    """Compatibility-stable bounded write modes."""

    OVERWRITE = "overwrite"
    APPEND = "append"
    CREATE = "create"


__all__ = ["WriteMode"]
