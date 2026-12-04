"""Token-level common-prefix decomposition and correctness auditing."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence


@dataclass(frozen=True)
class PrefixSplit:
    """A lossless longest-common-prefix split."""

    common_prefix: tuple[int, ...]
    suffixes: tuple[tuple[int, ...], ...]

    def reconstruct(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self.common_prefix + suffix for suffix in self.suffixes)

    def to_dict(self) -> dict:
        return {
            "common_prefix": list(self.common_prefix),
            "suffixes": [list(suffix) for suffix in self.suffixes],
        }


@dataclass(frozen=True)
class PrefixAudit:
    """Input-boundary checks required by Gate A."""

    branch_count: int
    input_lengths: tuple[int, ...]
    common_prefix_tokens: int
    common_prefix_ratio_to_shortest: float
    video_token_counts: tuple[int, ...]
    video_token_ranges: tuple[tuple[int, int] | None, ...]
    video_positions_equal: bool
    video_inside_common_prefix: bool
    reconstruction_exact: bool

    def to_dict(self) -> dict:
        return asdict(self)


def split_common_prefix(token_rows: Sequence[Sequence[int]]) -> PrefixSplit:
    """Split token rows into their exact longest common prefix and suffixes."""

    if not token_rows:
        raise ValueError("token_rows must contain at least one row")
    normalized = tuple(tuple(int(token) for token in row) for row in token_rows)
    if any(not row for row in normalized):
        raise ValueError("token rows must not be empty")

    common_length = 0
    for values in zip(*normalized):
        if len(set(values)) != 1:
            break
        common_length += 1

    common_prefix = normalized[0][:common_length]
    suffixes = tuple(row[common_length:] for row in normalized)
    split = PrefixSplit(common_prefix=common_prefix, suffixes=suffixes)
    if split.reconstruct() != normalized:
        raise AssertionError("prefix split is not lossless")
    return split


def _token_range(row: Sequence[int], token_id: int) -> tuple[int, int] | None:
    positions = [index for index, value in enumerate(row) if int(value) == token_id]
    if not positions:
        return None
    return positions[0], positions[-1] + 1


def audit_prefix_split(token_rows: Sequence[Sequence[int]], video_token_id: int) -> PrefixAudit:
    """Audit losslessness and the multimodal boundary for one fan-out group."""

    normalized = tuple(tuple(int(token) for token in row) for row in token_rows)
    split = split_common_prefix(normalized)
    ranges = tuple(_token_range(row, video_token_id) for row in normalized)
    counts = tuple(sum(token == video_token_id for token in row) for row in normalized)
    positions = tuple(
        tuple(index for index, token in enumerate(row) if token == video_token_id)
        for row in normalized
    )
    shortest = min(map(len, normalized))
    return PrefixAudit(
        branch_count=len(normalized),
        input_lengths=tuple(map(len, normalized)),
        common_prefix_tokens=len(split.common_prefix),
        common_prefix_ratio_to_shortest=len(split.common_prefix) / shortest,
        video_token_counts=counts,
        video_token_ranges=ranges,
        video_positions_equal=len(set(positions)) == 1,
        video_inside_common_prefix=all(
            token_range is not None and token_range[1] <= len(split.common_prefix)
            for token_range in ranges
        ),
        reconstruction_exact=split.reconstruct() == normalized,
    )
