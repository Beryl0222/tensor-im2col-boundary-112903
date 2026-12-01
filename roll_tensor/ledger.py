"""Training-batch ledger over the coil exchange protocol.

Mapping to the exchange format:

* A batch registers the outputs and loss heads it needs (``expected``) at the
  start; stations then submit overlapping windows.
* ``(head, row, col, group)`` is a contribution identity.
  - Same identity, same value from several active sources = numeric *resend*:
    one contribution, not two.
  - Same identity, different values from active sources = *disputed*: both
    sources keep their own window and value as basis; the identity contributes
    nothing until the conflict is withdrawn.
  - Different loss heads for one physical output are independent and are
    summed, never collapsed.
* A late strip may complete the same forward context.  A change to step,
  dilation, physical kernel, boundary rule, or a value already used makes a
  *different* context: old outputs/upstream values are never spliced in.
* Unexposure blocks only outputs whose receptive field genuinely reads that
  strip.  True zero extension is a constant and never a dependency.
* The optimizer only receives physical gradients from one legal forward
  context whose expected identities are all accepted and undisputed.
  Diagnostics can still read uncontested features and local gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .exchange import Bundle, ContributionRecord, Entry, RequestSpec, TrainBatchSpec
from .geom import (BlockedByExposure, backward_request, build_scan,
                   forward_request)
from .sheet import Sheet, Tile


class BatchError(RuntimeError):
    """A batch-level invariant was violated."""


class ContextMismatch(BatchError):
    """An update changed the forward context; old values cannot be reused."""


@dataclass(frozen=True)
class IdentityStatus:
    identity: tuple[str, int, int, int]
    accepted: bool
    disputed: bool
    value: float | None
    sources: tuple[str, ...]
    waiting_on: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return self.accepted and not self.disputed and not self.waiting_on


class ForwardContext:
    """Immutable forward semantics: request shape rules plus kernel identity."""

    def __init__(self, request: RequestSpec, kernel_fingerprint: tuple):
        self.request = request
        self.kernel_fingerprint = kernel_fingerprint

    @property
    def key(self) -> tuple:
        return (self.request.semantics, self.kernel_fingerprint)

    def check(self, request: RequestSpec, kernel_fingerprint: tuple) -> None:
        if request.semantics != self.request.semantics:
            raise ContextMismatch(
                "step/dilation/boundary changed: a new forward context is required")
        if kernel_fingerprint != self.kernel_fingerprint:
            raise ContextMismatch(
                "physical kernel changed: prior outputs and upstream values are stale")


def output_dependencies(sheet: Sheet, request: RequestSpec, kernel,
                        row: int, col: int) -> frozenset[str]:
    """Strips an output reads that are currently unexposed (its true deps)."""

    scan = build_scan(sheet, request,
                      Tile(row, col, row + 1, col + 1, request.step), kernel)
    return scan.blocked_by[0]


class TrainingBatch:
    """A registered batch with the contribution ledger and the optimizer gate."""

    def __init__(self, ledger: "Ledger", spec: TrainBatchSpec, context: ForwardContext,
                 sheet: Sheet):
        self.ledger = ledger
        self.spec = spec
        self.context = context
        self.sheet = sheet
        self.slots: dict[tuple[str, int, int, int], list[ContributionRecord]] = {}
        # Rows whose values had already been used, with their source strip.
        self._used_rows: dict[int, str | None] = {}
        self.optimizer_sealed = False

    # -- registration / completion -------------------------------------
    @property
    def required_outputs(self) -> frozenset[tuple[int, int, int]]:
        return self.spec.outputs

    def _snapshot_used_rows(self) -> None:
        """Remember which strip served each currently exposed row."""

        for row in range(self.sheet.shape[0]):
            if self.sheet.row_exposed(row):
                strip = self.sheet.strip_for_row(row)
                self._used_rows.setdefault(row, strip.id if strip else None)

    def accept_late_strip(self, strip_id: str) -> None:
        """Expose a late strip only if the same forward context still holds."""

        self._snapshot_used_rows()
        before = {row: (self.sheet.strip_for_row(row).id
                        if self.sheet.strip_for_row(row) else None)
                  for row in self._used_rows}
        self.sheet.expose(strip_id)
        for row, old_strip in self._used_rows.items():
            strip = self.sheet.strip_for_row(row)
            new_strip = strip.id if strip else None
            if old_strip is not None and new_strip != old_strip and \
                    self.sheet.row_exposed(row):
                raise ContextMismatch(
                    f"row {row} already used strip {old_strip!r}; "
                    f"exposing {strip_id!r} would change old values")

    def forward_is_complete(self) -> bool:
        result = forward_request(self.sheet, self.context.request,
                                 self.ledger.bundle.kernel, self.ledger.max_cells)
        for _, r, c, g in self.spec.expected:
            if result.blocked[(r, c)]:
                return False
            if np.isnan(result.outputs[(r, c, g)]):
                return False
        return True

    # -- contribution ledger -------------------------------------------
    def record(self, contribution: ContributionRecord) -> None:
        if contribution.batch != self.spec.id:
            raise BatchError(f"contribution targets batch {contribution.batch!r}")
        if contribution.source not in self.ledger.active_sources:
            raise BatchError(
                f"source {contribution.source!r} is not in the active version "
                f"{self.ledger.active_version!r}")
        for entry in contribution.entries:
            slot = self.slots.setdefault(entry.identity, [])
            # An identical record from the same source is a numeric resend and
            # must not inflate the ledger.  A differing value from that source
            # is kept as separate evidence (its own basis) and creates a dispute.
            duplicate = any(
                existing.source == contribution.source
                and existing.window == contribution.window
                and any(e.identity == entry.identity and e.value == entry.value
                        for e in existing.entries)
                for existing in slot
            )
            if not duplicate:
                slot.append(contribution)
        self.optimizer_sealed = False

    def withdraw_source(self, source: str) -> None:
        """Physically drop a source's entries; kept evidence for others remains."""

        for identity, records in list(self.slots.items()):
            kept = [r for r in records if r.source != source]
            if kept:
                self.slots[identity] = kept
            else:
                del self.slots[identity]
        self.optimizer_sealed = False

    def _effective(self, identity) -> list[tuple[ContributionRecord, Entry]]:
        """Records still active under the currently selected version."""

        records = self.slots.get(identity, [])
        return [(r, e) for r in records
                if r.source in self.ledger.active_sources
                for e in r.entries if e.identity == identity]

    def identity_status(self, identity: tuple[str, int, int, int]) -> IdentityStatus:
        evidence = self._effective(identity)
        _, row, col, _ = identity
        waiting = tuple(sorted(output_dependencies(
            self.sheet, self.context.request, self.ledger.bundle.kernel, row, col)))
        if not evidence:
            return IdentityStatus(identity, False, False, None, (), waiting)
        sources = tuple(sorted(r.source for r, _ in evidence))
        values = [e.value for _, e in evidence]
        if len({round(v, 12) for v in values}) > 1:
            return IdentityStatus(identity, False, True, None, sources, waiting)
        if waiting:
            return IdentityStatus(identity, False, False, values[0], sources, waiting)
        return IdentityStatus(identity, True, False, values[0], sources, waiting)

    def source_basis(self, identity: tuple[str, int, int, int]
                     ) -> dict[str, list[dict]]:
        """Per-source evidence (window + value), retained for disputed identities."""

        out: dict[str, list[dict]] = {}
        for record in self.slots.get(identity, []):
            for entry in record.entries:
                if entry.identity != identity:
                    continue
                out.setdefault(record.source, []).append({
                    "window": record.window,
                    "value": entry.value,
                    "effective": record.source in self.ledger.active_sources,
                })
        return out

    # -- aggregation ---------------------------------------------------
    def aggregate_douts(self) -> tuple[
            dict[tuple[int, int, int], float], tuple[IdentityStatus, ...]]:
        """Sum accepted heads per physical output; resends count once."""

        aggregated: dict[tuple[int, int, int], float] = {}
        statuses = []
        for identity in self.spec.expected:
            status = self.identity_status(identity)
            statuses.append(status)
            if status.ready:
                out = (identity[1], identity[2], identity[3])
                aggregated[out] = aggregated.get(out, 0.0) + float(status.value)
        return aggregated, tuple(statuses)

    def all_ready(self) -> bool:
        return all(self.identity_status(i).ready for i in self.spec.expected)

    def dispute_report(self) -> dict[tuple[str, int, int, int], dict[str, list[dict]]]:
        return {i: self.source_basis(i) for i in self.spec.expected
                if self.identity_status(i).disputed}

    # -- optimizer gate ------------------------------------------------
    def sealed_physical_gradients(self) -> tuple[np.ndarray, np.ndarray]:
        """The only gradients the optimizer may consume; all-or-nothing."""

        if self.optimizer_sealed:
            raise BatchError("optimizer already consumed this batch")
        statuses = [self.identity_status(i) for i in self.spec.expected]
        if any(s.disputed for s in statuses):
            raise BatchError("disputed identities remain; optimizer is blocked")
        if any(s.waiting_on for s in statuses):
            raise BatchError("contributions still wait on unexposed strips")
        if not all(s.accepted for s in statuses):
            raise BatchError("not all expected identities were accepted")
        if not self.forward_is_complete():
            raise BatchError("forward is not complete in this context")
        douts, _ = self.aggregate_douts()
        try:
            result = backward_request(self.sheet, self.context.request,
                                      self.ledger.bundle.kernel, douts,
                                      self.ledger.max_cells)
        except BlockedByExposure as exc:
            raise BatchError(str(exc)) from exc
        self.optimizer_sealed = True
        return result.dinput, result.dkernel

    # -- diagnostics (permitted during disputes) -----------------------
    def local_gradients(self) -> dict[str, dict[tuple[int, int, int], float]]:
        """Per-head local gradients from accepted, undisputed identities only."""

        out: dict[str, dict[tuple[int, int, int], float]] = {}
        for identity in self.spec.expected:
            status = self.identity_status(identity)
            if not status.ready:
                continue
            out.setdefault(identity[0], {})[(identity[1], identity[2], identity[3])] = \
                float(status.value)
        return out

    def independent_features(self) -> dict[tuple[int, int, int], float]:
        """Forward features; disputed or exposure-blocked outputs are NaN."""

        result = forward_request(self.sheet, self.context.request,
                                 self.ledger.bundle.kernel, self.ledger.max_cells)
        features: dict[tuple[int, int, int], float] = {}
        disputed_outputs = {i[1:4] for i in self.spec.expected
                            if self.identity_status(i).disputed}
        for (r, c, g), value in result.outputs.items():
            if result.blocked[(r, c)] or (r, c, g) in disputed_outputs:
                features[(r, c, g)] = float("nan")
            else:
                features[(r, c, g)] = value
        return features

    def cell_report(self) -> dict[tuple[int, int, int], dict]:
        """Query which cells are reliable and what blocks gradients."""

        report: dict[tuple[int, int, int], dict] = {}
        for r, c, g in self.spec.outputs:
            deps = output_dependencies(
                self.sheet, self.context.request, self.ledger.bundle.kernel, r, c)
            heads = {head: self.identity_status((head, r, c, g))
                     for head in self.spec.heads}
            report[(r, c, g)] = {
                "forward_reliable": not deps,
                "blocked_by_exposure": deps,
                "heads": {h: ("disputed" if s.disputed
                              else "waiting" if s.waiting_on
                              else "ready" if s.ready else "missing")
                          for h, s in heads.items()},
                "gradient_allowed": all(s.ready for s in heads.values()) and not deps,
            }
        return report


class Ledger:
    """Owns the bundle, the sheet, the active contribution version and batches."""

    def __init__(self, bundle: Bundle, available: Iterable[str] | None = None,
                 max_cells: int | None = None):
        self.bundle = bundle
        if max_cells is None:
            if bundle.limits.workspace_cells is None:
                raise ValueError("no workspace budget supplied")
            max_cells = bundle.limits.workspace_cells
        self.max_cells = int(max_cells)
        self.sheet = Sheet(bundle, available)
        self._version = None
        self.select_version(next(iter(bundle.versions)) if bundle.versions else None)
        self.batches: dict[str, TrainingBatch] = {}

    # -- version --------------------------------------------------------
    @property
    def active_version(self) -> str | None:
        return self._version

    @property
    def active_sources(self) -> frozenset[str]:
        if self._version is None:
            return frozenset()
        return self.bundle.version(self._version).sources

    def select_version(self, version_id: str | None) -> None:
        if version_id is None:
            self._version = None
            return
        self.bundle.version(version_id)  # validate
        self._version = version_id
        for batch in getattr(self, "batches", {}).values():
            batch.optimizer_sealed = False

    # -- batches -------------------------------------------------------
    def start_batch(self, batch_id: str) -> TrainingBatch:
        spec = self.bundle.train_batch(batch_id)
        if spec.starts_on is None:
            request = next(iter(self.bundle.requests.values()))
        else:
            request = self.bundle.request(spec.starts_on)
        context = ForwardContext(request, self.bundle.kernel.fingerprint())
        batch = TrainingBatch(self, spec, context, self.sheet)
        batch._snapshot_used_rows()
        self.batches[batch_id] = batch
        return batch

    def complete_batch_on(self, batch: TrainingBatch, request_id: str) -> None:
        """Fill a batch forward with a same-semantics late request."""

        request = self.bundle.request(request_id)
        batch.context.check(request, self.bundle.kernel.fingerprint())
        # Expose everything the completion request declares; any strip that
        # would change already-used rows raises ContextMismatch inside.
        already = self.sheet.available
        for strip_id in sorted(request.available - already):
            batch.accept_late_strip(strip_id)
        batch.context = ForwardContext(request, self.bundle.kernel.fingerprint())
        batch.optimizer_sealed = False

    def contribute_from_bundle(self, batch: TrainingBatch,
                               sources: Iterable[str] | None = None) -> None:
        sources = set(sources) if sources is not None else set(self.active_sources)
        for record in self.bundle.contributions:
            if record.batch != batch.spec.id:
                continue
            if record.source in sources:
                batch.record(record)

    # -- queries -------------------------------------------------------
    def status_table(self, batch: TrainingBatch) -> dict[str, list[dict]]:
        table: dict[str, list[dict]] = {"ready": [], "blocked": [], "disputed": [],
                                        "waiting": []}
        for identity in batch.spec.expected:
            status = batch.identity_status(identity)
            row = {"identity": identity, "value": status.value,
                   "sources": status.sources, "waiting_on": status.waiting_on}
            if status.disputed:
                table["disputed"].append(row)
            elif status.waiting_on:
                table["waiting"].append(row)
            elif status.accepted:
                table["ready"].append(row)
            else:
                table["blocked"].append(row)
        return table
