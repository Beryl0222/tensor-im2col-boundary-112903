"""Loading and validating the coil-tensor exchange bundle.

The exchange package is deliberately declarative: shapes, strips, requests,
kernel aliases, training batches and contribution versions.  Everything else in
this repository derives its behaviour from these declarations, so the same code
runs for a different sheet shape, boundary rule or reported window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

BOUNDARY_RULES = frozenset({"zero", "clamp", "periodic"})


def _pair(value: Any, name: str) -> tuple[int, int]:
    try:
        a, b = value
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{name} must contain exactly two entries") from exc
    return int(a), int(b)


def _window(value: Any) -> tuple[int, int, int, int]:
    try:
        r0, c0, r1, c1 = value
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError("window must contain four half-open bounds") from exc
    return int(r0), int(c0), int(r1), int(c1)


@dataclass(frozen=True)
class Strip:
    """A physical coil strip; rows are half-open and generated from ``seed``."""

    id: str
    row_start: int
    row_end: int
    seed: int

    @property
    def nrows(self) -> int:
        return self.row_end - self.row_start

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Strip":
        start, end = _pair(raw["rows"], "strip rows")
        if end <= start:
            raise ValueError(f"strip {raw.get('id')!r} has an empty row range")
        return cls(id=str(raw["id"]), row_start=start, row_end=end,
                   seed=int(raw["seed"]))

    def covers(self, row: int) -> bool:
        return self.row_start <= row < self.row_end


@dataclass(frozen=True)
class RequestSpec:
    """One forward context request (step, dilation, boundary, availability)."""

    id: str
    step: tuple[int, int]
    dilation: tuple[int, int]
    boundary: tuple[str, str]
    available: frozenset[str]
    window: tuple[int, int, int, int]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RequestSpec":
        boundary = tuple(str(v) for v in raw["boundary"])
        if len(boundary) != 2:
            raise ValueError("boundary must name a rule for each axis")
        if not set(boundary) <= BOUNDARY_RULES:
            raise ValueError(f"unknown boundary rule in {boundary!r}")
        step = _pair(raw["step"], "step")
        dilation = _pair(raw["dilation"], "dilation")
        if min(step) < 1 or min(dilation) < 1:
            raise ValueError("step and dilation must be positive")
        return cls(
            id=str(raw["id"]),
            step=step,
            dilation=dilation,
            boundary=boundary,  # type: ignore[arg-type]
            available=frozenset(str(x) for x in raw.get("available", ())),
            window=_window(raw["partial"]),
        )

    @property
    def semantics(self) -> tuple[Any, ...]:
        """Everything that defines a forward context except availability/window."""
        return (self.step, self.dilation, self.boundary)


@dataclass(frozen=True)
class KernelSpec:
    """Logical 3x3 (or kx ky) slots mapped to unique physical weights."""

    shape: tuple[int, int]
    physical: tuple[float, ...]
    aliases: tuple[tuple[int, ...], ...]

    @property
    def nslots(self) -> int:
        return self.shape[0] * self.shape[1]

    @property
    def ngroups(self) -> int:
        return len(self.aliases)

    def physical_array(self):
        import numpy as np

        return np.asarray(self.physical, dtype=np.float64)

    def alias_array(self, group: int):
        import numpy as np

        return np.asarray(self.aliases[group], dtype=np.int64)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "KernelSpec":
        shape = _pair(raw["kernel_shape"], "kernel_shape")
        physical = tuple(float(v) for v in raw["physical_kernel"])
        aliases = tuple(tuple(int(v) for v in row) for row in raw["kernel_aliases"])
        if shape[0] < 1 or shape[1] < 1:
            raise ValueError("kernel_shape must be positive")
        nslots = shape[0] * shape[1]
        for group, row in enumerate(aliases):
            if len(row) != nslots:
                raise ValueError(
                    f"kernel alias group {group} has {len(row)} slots, expected {nslots}")
            if any(not 0 <= idx < len(physical) for idx in row):
                raise ValueError(f"kernel alias group {group} references a missing weight")
        if not aliases:
            raise ValueError("at least one kernel alias group is required")
        return cls(shape=shape, physical=physical, aliases=aliases)

    def fingerprint(self) -> tuple[Any, ...]:
        return self.shape, self.physical, self.aliases


@dataclass(frozen=True)
class Entry:
    """A loss-head contribution for one logical output identity."""

    head: str
    row: int
    col: int
    group: int
    value: float

    @property
    def identity(self) -> tuple[str, int, int, int]:
        return (self.head, self.row, self.col, self.group)

    @property
    def output(self) -> tuple[int, int, int]:
        return (self.row, self.col, self.group)

    @classmethod
    def from_row(cls, row: Iterable[Any]) -> "Entry":
        head, out_row, out_col, group, value = row
        return cls(str(head), int(out_row), int(out_col), int(group), float(value))


@dataclass(frozen=True)
class ContributionRecord:
    source: str
    batch: str
    window: tuple[int, int, int, int]
    entries: tuple[Entry, ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ContributionRecord":
        entries = tuple(Entry.from_row(r) for r in raw["entries"])
        return cls(
            source=str(raw["source"]),
            batch=str(raw["batch"]),
            window=_window(raw["window"]),
            entries=entries,
        )


@dataclass(frozen=True)
class VersionSpec:
    id: str
    sources: frozenset[str]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "VersionSpec":
        return cls(str(raw["id"]), frozenset(str(s) for s in raw["sources"]))


@dataclass(frozen=True)
class TrainBatchSpec:
    id: str
    starts_on: str | None
    may_complete_on: str | None
    expected: tuple[tuple[str, int, int, int], ...]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TrainBatchSpec":
        expected = tuple(
            (str(h), int(r), int(c), int(g))
            for h, r, c, g in raw["expected"]
        )
        if len(set(expected)) != len(expected):
            raise ValueError(f"batch {raw.get('id')!r} lists duplicate identities")
        return cls(
            id=str(raw["id"]),
            starts_on=None if raw.get("starts_on") is None else str(raw["starts_on"]),
            may_complete_on=(
                None if raw.get("may_complete_on") is None else str(raw["may_complete_on"])
            ),
            expected=expected,
        )

    @property
    def heads(self) -> frozenset[str]:
        return frozenset(ident[0] for ident in self.expected)

    @property
    def outputs(self) -> frozenset[tuple[int, int, int]]:
        return frozenset((r, c, g) for _, r, c, g in self.expected)


@dataclass(frozen=True)
class Limits:
    workspace_cells: int | None = None
    atol: float = 1e-8
    large_shape: tuple[int, int, int] | None = None

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Limits":
        large = raw.get("large_shape")
        return cls(
            workspace_cells=None if raw.get("workspace_cells") is None
            else int(raw["workspace_cells"]),
            atol=float(raw.get("atol", 1e-8)),
            large_shape=None if large is None else tuple(int(x) for x in large),  # type: ignore[arg-type]
        )


@dataclass
class Bundle:
    shape: tuple[int, int, int]
    strips: tuple[Strip, ...]
    kernel: KernelSpec
    requests: dict[str, RequestSpec]
    limits: Limits
    train_batches: dict[str, TrainBatchSpec]
    contributions: tuple[ContributionRecord, ...]
    versions: dict[str, VersionSpec]
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Bundle":
        shape = tuple(int(x) for x in raw["shape"])
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("shape must be [rows, cols, channels] with positive entries")
        strips = tuple(Strip.from_dict(s) for s in raw["strips"])
        ids = [s.id for s in strips]
        if len(set(ids)) != len(ids):
            raise ValueError("strip ids must be unique")
        kernel = KernelSpec.from_dict(raw)
        channels = shape[2]
        if kernel.ngroups != channels:
            raise ValueError(
                f"kernel has {kernel.ngroups} groups but shape has {channels} channels")
        for strip in strips:
            if strip.row_end > shape[0]:
                raise ValueError(f"strip {strip.id!r} extends past the sheet")
        requests = {
            str(r["id"]): RequestSpec.from_dict(r) for r in raw["requests"]
        }
        if len(requests) != len(raw["requests"]):
            raise ValueError("request ids must be unique")
        batches = {
            str(b["id"]): TrainBatchSpec.from_dict(b) for b in raw.get("train_batches", ())
        }
        versions = {
            str(v["id"]): VersionSpec.from_dict(v)
            for v in raw.get("contribution_versions", ())
        }
        contributions = tuple(
            ContributionRecord.from_dict(c) for c in raw.get("contributions", ())
        )
        return cls(
            shape=shape,
            strips=strips,
            kernel=kernel,
            requests=requests,
            limits=Limits.from_dict(raw.get("limits", {})),
            train_batches=batches,
            contributions=contributions,
            versions=versions,
            raw=raw,
        )

    @classmethod
    def load(cls, path: str | Path) -> "Bundle":
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def request(self, request_id: str) -> RequestSpec:
        try:
            return self.requests[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown request {request_id!r}") from exc

    def train_batch(self, batch_id: str) -> TrainBatchSpec:
        try:
            return self.train_batches[batch_id]
        except KeyError as exc:
            raise KeyError(f"unknown training batch {batch_id!r}") from exc

    def version(self, version_id: str) -> VersionSpec:
        try:
            return self.versions[version_id]
        except KeyError as exc:
            raise KeyError(f"unknown contribution version {version_id!r}") from exc


def load_bundle(path: str | Path) -> Bundle:
    """Load an exchange bundle from JSON (no hardware or weights required)."""

    return Bundle.load(path)
