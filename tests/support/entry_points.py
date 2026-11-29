"""Small fake entry point used by data plugin contract tests."""

from dataclasses import dataclass
from typing import Any


@dataclass
class FakeEntryPoint:
    name: str
    value: Any

    def load(self) -> Any:
        if isinstance(self.value, Exception):
            raise self.value
        return self.value
