"""Application-level parent/child lifecycle on top of vLLM native Paged KV."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence


class RequestState(str, Enum):
    QUEUED = "queued"
    ACTIVE = "active"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class ChildSpec:
    name: str
    prompt: Any


@dataclass
class ChildResult:
    name: str
    request_id: str
    state: RequestState
    output: Any | None = None
    error: str | None = None
    finished_at: float | None = None


@dataclass
class GroupResult:
    group_id: str
    state: RequestState
    started_at: float
    finished_at: float
    children: dict[str, ChildResult]
    cancel_reason: str | None = None

    @property
    def elapsed_seconds(self) -> float:
        return self.finished_at - self.started_at


@dataclass
class GroupHandle:
    group_id: str
    engine: Any
    request_ids: tuple[str, ...]
    state: RequestState = RequestState.QUEUED
    _cancelled: bool = False
    _cancel_reason: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def cancel(self, reason: str = "cancelled") -> None:
        """Idempotently abort every non-terminal child."""

        if self._cancelled:
            return
        self._cancelled = True
        self._cancel_reason = reason
        self.state = RequestState.CANCELLED
        self.events.append({"event": "cancel", "reason": reason, "time": time.perf_counter()})
        self.engine.abort(self.request_ids)


async def _consume_child(engine, spec: ChildSpec, sampling_params, request_id: str):
    latest = None
    async for output in engine.generate(
        spec.prompt,
        sampling_params,
        request_id=request_id,
    ):
        latest = output
    if latest is None:
        raise RuntimeError(f"request {request_id} produced no output")
    return latest, time.perf_counter()


async def run_group(
    engine,
    children: Sequence[ChildSpec],
    sampling_params,
    group_id: str,
    *,
    timeout_seconds: float | None = None,
    cancel_after_seconds: float | None = None,
) -> GroupResult:
    if not children:
        raise ValueError("group must contain at least one child")
    request_ids = tuple(
        f"{group_id}:{index}:{child.name}"
        for index, child in enumerate(children)
    )
    handle = GroupHandle(group_id, engine, request_ids)
    started = time.perf_counter()
    handle.state = RequestState.ACTIVE
    tasks = {
        child.name: asyncio.create_task(
            _consume_child(
                engine,
                child,
                sampling_params,
                request_id,
            )
        )
        for child, request_id in zip(children, request_ids)
    }

    cancel_task = None
    if cancel_after_seconds is not None:
        async def delayed_cancel():
            await asyncio.sleep(cancel_after_seconds)
            handle.cancel("scheduled-cancel")

        cancel_task = asyncio.create_task(delayed_cancel())

    async def collect():
        results = {}
        for child, request_id in zip(children, request_ids):
            task = tasks[child.name]
            try:
                output, finished_at = await task
                state = (
                    RequestState.CANCELLED
                    if handle._cancelled
                    else RequestState.COMPLETED
                )
                results[child.name] = ChildResult(
                    child.name,
                    request_id,
                    state,
                    output=output,
                    finished_at=finished_at,
                )
            except asyncio.CancelledError:
                results[child.name] = ChildResult(
                    child.name,
                    request_id,
                    RequestState.CANCELLED,
                    finished_at=time.perf_counter(),
                )
            except Exception as exc:  # noqa: BLE001
                results[child.name] = ChildResult(
                    child.name,
                    request_id,
                    RequestState.FAILED,
                    error=repr(exc),
                    finished_at=time.perf_counter(),
                )
        return results

    collect_task = asyncio.create_task(collect())
    try:
        if timeout_seconds is None:
            child_results = await collect_task
        else:
            child_results = await asyncio.wait_for(
                asyncio.shield(collect_task),
                timeout_seconds,
            )
    except asyncio.TimeoutError:
        handle.cancel("timeout")
        for task in tasks.values():
            task.cancel()
        child_results = await collect_task
    finally:
        if cancel_task is not None:
            cancel_task.cancel()

    states = {result.state for result in child_results.values()}
    if handle._cancelled:
        final_state = RequestState.CANCELLED
    elif RequestState.FAILED in states:
        handle.cancel("child-failed")
        final_state = RequestState.FAILED
    elif states == {RequestState.COMPLETED}:
        final_state = RequestState.COMPLETED
    else:
        final_state = RequestState.FAILED
    handle.state = final_state
    return GroupResult(
        group_id=group_id,
        state=final_state,
        started_at=started,
        finished_at=time.perf_counter(),
        children=child_results,
        cancel_reason=handle._cancel_reason,
    )
