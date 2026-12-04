"""Runtime-only compatibility and observability patches for vLLM."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class PatchReport:
    nested_processor_hashing: str = "not-needed"
    kv_manager_metrics: str = "native"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def patch_nested_processor_hashing(report: PatchReport) -> None:
    """Patch only releases that still expose shallow hash wrappers."""

    try:
        from vllm.transformers_utils.processor import HashableDict, HashableList
    except (ImportError, AttributeError):
        report.nested_processor_hashing = "api-absent"
        return
    try:
        hash(HashableDict({"nested": [1, 2]}))
        report.nested_processor_hashing = "native-recursive"
        return
    except TypeError:
        pass
    HashableDict.__hash__ = lambda self: hash(_freeze(dict(self)))
    HashableList.__hash__ = lambda self: hash(_freeze(list(self)))
    report.nested_processor_hashing = "monkey-patched"


def apply_runtime_patches() -> PatchReport:
    report = PatchReport()
    patch_nested_processor_hashing(report)
    return report
