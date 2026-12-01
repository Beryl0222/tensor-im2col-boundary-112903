"""Chunked (tiled) convolution over a coil sheet, plus both adjoints.

Encoded invariants:

* Logical output ``(r, c)`` has its window centre at ``(r*step_r, c*step_c)``;
  slot ``(kr, kc)`` is read at offset ``(kr-ctr_r)*dil_r, (kc-ctr_c)*dil_c``
  where ``ctr = (kernel_axis - 1) // 2`` is taken per axis.
* Each axis has its own boundary rule.  ``zero`` makes an out-of-domain item a
  constant with no input adjoint.  ``clamp`` and ``periodic`` map it back to a
  real pixel; those repeated references are kept, not deduplicated.
* A row not covered by an exposed strip is unknown; outputs whose windows
  genuinely read it are blocked, not computed with a silent zero.
* A tile holds at most ``budget`` logical output cells, so no full-sheet
  ``im2col`` is ever materialised.  Only a tile-local input patch is gathered.

Two independent routes exist for each adjoint:

* input: :func:`input_adjoint_scatter` (per reference) vs.
  :func:`input_adjoint_by_reference` (group by physical pixel);
* kernel: :func:`kernel_adjoint` (scatter) vs. :func:`kernel_adjoint_by_alias`
  (per-slot sum onto the physical index).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .exchange import KernelSpec, RequestSpec
from .sheet import Sheet, Tile, TileGrid


UNCOVERED = "<uncovered>"


def _centre(kernel_axis: int) -> int:
    return (kernel_axis - 1) // 2


def map_axis(values: np.ndarray, length: int,
             rule: str) -> tuple[np.ndarray, np.ndarray]:
    """Map window coordinates onto this axis.

    Returns ``(mapped, real)`` where ``real`` is False only for true zero
    padding.  Clamp and periodic both return ``real=True``; the repeated
    coordinates are the rolled/copied references we must preserve.
    """

    inside = (values >= 0) & (values < length)
    if rule == "zero":
        return np.clip(values, 0, max(length - 1, 0)), inside
    if rule == "clamp":
        return np.clip(values, 0, length - 1), np.ones(values.shape, dtype=bool)
    if rule == "periodic":
        return np.mod(values, length), np.ones(values.shape, dtype=bool)
    raise ValueError(f"unknown boundary rule {rule!r}")


def _tile_patch_raw(sheet: Sheet, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """Gather an in-domain sub-rectangle with unexposed rows left NaN."""
    patch = np.full((r1 - r0, c1 - c0, sheet.shape[2]), np.nan, dtype=np.float64)
    for strip in sheet.strips:
        if strip.id not in sheet.available:
            continue
        lo = max(r0, strip.row_start)
        hi = min(r1, strip.row_end)
        if hi <= lo:
            continue
        piece, piece_lo, _ = sheet.rows_window(strip.id, lo, hi, c0, c1)
        patch[piece_lo - r0:piece_lo - r0 + (hi - lo), :, :] = piece
    return patch


@dataclass
class TileScan:
    """Index/value material for one logical output tile.

    ``ref_slot[gi][s]`` describes kernel slot ``s`` for group ``groups[gi]``:
    arrays of shape ``(nrows, ncols)`` with source row/col, physical weight
    index, ``real`` (false for true zero padding) and ``exposed``.
    """

    request: RequestSpec
    tile: Tile
    groups: tuple[int, ...]
    outs: tuple[np.ndarray, np.ndarray]
    ref_slot: tuple[tuple[dict[str, np.ndarray], ...], ...]
    forward: np.ndarray
    blocked_by: tuple[frozenset[str], ...]
    blocked: np.ndarray
    origin_r: int
    origin_c: int

    @property
    def nslots(self) -> int:
        return len(self.ref_slot[0]) if self.ref_slot else 0

    def real_references(self) -> int:
        """Every real slot read, counting a repeated pixel once per read."""

        return sum(int(np.count_nonzero(s["real"]))
                   for group in self.ref_slot for s in group)

    def unique_references(self) -> int:
        """Distinct physical (group, row, col) pixels touched by this tile."""

        seen: set[tuple[int, int, int]] = set()
        for gi, group in enumerate(self.ref_slot):
            for slot in group:
                real = slot["real"]
                rr = slot["src_row"][real]
                cc = slot["src_col"][real]
                seen.update((self.groups[gi], int(r), int(c))
                            for r, c in zip(rr, cc))
        return len(seen)

    def reference_counts(self) -> dict[tuple[int, int, int], int]:
        """Physical pixel -> number of real references (repeat count)."""

        if not self.ref_slot:
            return {}
        group_parts = []
        row_parts = []
        col_parts = []
        for gi, group in enumerate(self.ref_slot):
            for slot in group:
                real = slot["real"]
                group_parts.append(np.full(int(real.sum()), self.groups[gi],
                                           dtype=np.int64))
                row_parts.append(slot["src_row"][real].astype(np.int64, copy=False))
                col_parts.append(slot["src_col"][real].astype(np.int64, copy=False))
        if not group_parts:
            return {}
        g = np.concatenate(group_parts)
        r = np.concatenate(row_parts)
        c = np.concatenate(col_parts)
        span = int(c.max()) + 1 if c.size else 1
        span_rows = int(r.max()) + 1 if r.size else 1
        key = (g * span_rows + r) * span + c
        uniq, counts = np.unique(key, return_counts=True)
        out: dict[tuple[int, int, int], int] = {}
        for k, n in zip(uniq.tolist(), counts.tolist()):
            gg = k // (span_rows * span)
            rem = k % (span_rows * span)
            rr = rem // span
            cc = rem % span
            out[(int(gg), int(rr), int(cc))] = int(n)
        return out


def build_scan(sheet: Sheet, request: RequestSpec, tile: Tile,
               kernel: KernelSpec, groups: Sequence[int] | None = None) -> TileScan:
    """Build the shared index map for a tile (used by forward and adjoints)."""

    rows, cols, _ = sheet.shape
    if groups is None:
        groups = tuple(range(kernel.ngroups))
    groups = tuple(groups)
    kh, kw = kernel.shape
    cr, cc = _centre(kh), _centre(kw)
    step_r, step_c = request.step
    dil_r, dil_c = request.dilation
    row_rule, col_rule = request.boundary

    out_r = tile.row0 + np.arange(tile.nrows)
    out_c = tile.col0 + np.arange(tile.ncols)

    h, w, _ = sheet.shape
    # Per-axis mapping; repeated clamp/periodic coordinates are kept.  Mapped
    # coordinates always land in-domain, so one bounded buffer (origin at the
    # smallest mapped coordinate) holds everything this tile reads.
    centre_r = (out_r * step_r)[:, None]
    centre_c = (out_c * step_c)[None, :]
    slot_maps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for slot in range(kh * kw):
        kr, kc = divmod(slot, kw)
        raw_r = centre_r + (kr - cr) * dil_r
        raw_c = centre_c + (kc - cc) * dil_c
        src_r, real_r = map_axis(raw_r, h, row_rule)
        src_c, real_c = map_axis(raw_c, w, col_rule)
        real = (np.broadcast_to(real_r, (tile.nrows, tile.ncols))
                & np.broadcast_to(real_c, (tile.nrows, tile.ncols)))
        src_r = np.broadcast_to(src_r, (tile.nrows, tile.ncols))
        src_c = np.broadcast_to(src_c, (tile.nrows, tile.ncols))
        slot_maps.append((src_r, src_c, real))

    real_items = [m[2] for m in slot_maps]
    all_r = np.concatenate([m[0][real] for m, real in zip(slot_maps, real_items)]) \
        if slot_maps else np.array([0], dtype=np.int64)
    all_c = np.concatenate([m[1][real] for m, real in zip(slot_maps, real_items)]) \
        if slot_maps else np.array([0], dtype=np.int64)
    if all_r.size == 0:  # every slot is a true zero constant
        all_r, all_c = np.array([0]), np.array([0])
    pad_r0 = int(all_r.min())
    pad_c0 = int(all_c.min())
    pad_r1 = int(all_r.max()) + 1
    pad_c1 = int(all_c.max()) + 1

    pad_r1 = max(pad_r1, pad_r0 + 1)
    pad_c1 = max(pad_c1, pad_c0 + 1)
    buf = _tile_patch_raw(sheet, pad_r0, pad_r1, pad_c0, pad_c1)

    exposed_mask = np.array([sheet.row_exposed(r) for r in range(h)], dtype=bool)
    empty_strip = np.array([sheet.strip_for_row(r) is None
                            for r in range(h)], dtype=bool)
    global_rows = np.arange(pad_r0, pad_r0 + buf.shape[0])
    global_cols = np.arange(pad_c0, pad_c0 + buf.shape[1])
    physical = kernel.physical_array()

    all_slots: list[tuple[dict[str, np.ndarray], ...]] = []
    forward = np.zeros((tile.nrows, tile.ncols, len(groups)), dtype=np.float64)
    blocked = np.zeros((tile.nrows, tile.ncols), dtype=bool)
    dep_sets: list[set[str]] = [set() for _ in range(tile.nrows * tile.ncols)]

    for gi, g in enumerate(groups):
        aliases = kernel.alias_array(g)
        group_slots: list[dict[str, np.ndarray]] = []
        for slot in range(kh * kw):
            abs_r, abs_c, real = slot_maps[slot]
            # Zero padding can clip an out-of-domain coordinate to the sheet
            # edge, which may lie outside this narrow tile buffer; fold it
            # back so zeroth/simple tiles never index out of bounds.
            local_r = np.clip(abs_r, pad_r0, pad_r0 + buf.shape[0] - 1) - pad_r0
            local_c = np.clip(abs_c, pad_c0, pad_c0 + buf.shape[1] - 1) - pad_c0
            src_rows_global = global_rows[local_r]
            src_cols_global = global_cols[local_c]
            exposed = real & exposed_mask[src_rows_global]
            missing = real & ~exposed
            wid = int(aliases[slot])
            weight = float(physical[wid])
            x = np.where(exposed, buf[local_r, local_c, g], 0.0)
            forward[:, :, gi] += weight * x
            blocked |= missing
            if np.any(missing):
                no_strip = empty_strip[src_rows_global] & missing
                for r_off, c_off in zip(*np.nonzero(no_strip)):
                    dep_sets[r_off * tile.ncols + c_off].add(UNCOVERED)
                for r_off, c_off in zip(*np.nonzero(missing & ~no_strip)):
                    src_row = int(src_rows_global[r_off, c_off])
                    strip = sheet.strip_for_row(src_row)
                    dep_sets[r_off * tile.ncols + c_off].add(
                        strip.id if strip is not None else UNCOVERED)
            group_slots.append({
                "src_row": src_rows_global,
                "src_col": src_cols_global,
                "local_r": local_r,
                "local_c": local_c,
                "weight_index": np.full(local_r.shape, wid, dtype=np.int64),
                "weight": np.full(local_r.shape, weight, dtype=np.float64),
                "real": real,
                "exposed": exposed,
                "x": x,
            })
        all_slots.append(tuple(group_slots))

    forward[blocked, :] = np.nan
    return TileScan(
        request=request,
        tile=tile,
        groups=groups,
        outs=(out_r, out_c),
        ref_slot=tuple(all_slots),
        forward=forward,
        blocked_by=tuple(frozenset(s) for s in dep_sets),
        blocked=blocked,
        origin_r=pad_r0,
        origin_c=pad_c0,
    )


def input_adjoint_scatter(scan: TileScan, dout: np.ndarray,
                          dinput: np.ndarray) -> None:
    """Route A: scatter every real reference into its physical pixel.

    Periodic rolls and clamp copies reference one pixel several times; each
    read contributes ``w * dout`` separately, which is exactly why they must
    not be collapsed into one reference.
    """

    rows, cols, group_count = dinput.shape
    for gi, g in enumerate(scan.groups):
        for slot in scan.ref_slot[gi]:
            exposed = slot["exposed"]
            if not np.any(exposed):
                continue
            # dinput is (row, col, channel); a repeated pixel is hit several
            # times and each read adds its own term.
            flat = (slot["src_row"] * cols + slot["src_col"]) * group_count + g
            terms = (slot["weight"] * dout[:, :, gi])[exposed]
            np.add.at(dinput.reshape(-1), flat[exposed], terms)


def input_adjoint_by_reference(scan: TileScan, dout: np.ndarray,
                               dinput: np.ndarray) -> None:
    """Route B: recompute the adjoint grouped by the physical pixel read."""

    for gi, g in enumerate(scan.groups):
        gathered: dict[tuple[int, int], float] = {}
        for slot in scan.ref_slot[gi]:
            exposed = slot["exposed"]
            if not np.any(exposed):
                continue
            rr = slot["src_row"][exposed]
            cc = slot["src_col"][exposed]
            dz = (slot["weight"] * dout[:, :, gi])[exposed]
            for r, c, term in zip(rr.tolist(), cc.tolist(), dz.tolist()):
                key = (int(r), int(c))
                gathered[key] = gathered.get(key, 0.0) + float(term)
        for (r, c), acc in gathered.items():
            dinput[r, c, g] += acc


def kernel_adjoint(scan: TileScan, dout: np.ndarray,
                   dphysical: np.ndarray) -> None:
    """Accumulate onto physical weight indices, one term per slot read.

    Several logical slots may alias the same physical weight; the adjoint is
    reported on the physical index only.  True zero padding has ``x = 0`` and
    is skipped (it is never an input reference).
    """

    for gi, g in enumerate(scan.groups):
        for slot in scan.ref_slot[gi]:
            exposed = slot["exposed"]
            if not np.any(exposed):
                continue
            np.add.at(dphysical, slot["weight_index"][exposed],
                      slot["x"][exposed] * dout[:, :, gi][exposed])


def kernel_adjoint_by_alias(scan: TileScan, dout: np.ndarray,
                            physical_length: int) -> np.ndarray:
    """Route B: per-slot sum scattered onto the aliased physical index."""

    out = np.zeros(physical_length, dtype=np.float64)
    for gi, g in enumerate(scan.groups):
        for slot in scan.ref_slot[gi]:
            exposed = slot["exposed"]
            if not np.any(exposed):
                continue
            contrib = float(np.sum(slot["x"][exposed] * dout[:, :, gi][exposed]))
            out[int(slot["weight_index"][0, 0])] += contrib
    return out


@dataclass
class ForwardResult:
    outputs: dict[tuple[int, int, int], float]
    blocked: dict[tuple[int, int], frozenset[str]]
    tiles: int
    workspace_cells: int
    unique_references: int
    real_references: int
    reference_counts: dict[tuple[int, int, int], int]


def _in_window(request: RequestSpec, row: int, col: int) -> bool:
    """True when output ``(row, col)`` lies in the request's reported window."""

    r0, c0, r1, c1 = request.window
    return r0 <= row < r1 and c0 <= col < c1


def forward_request(sheet: Sheet, request: RequestSpec, kernel: KernelSpec,
                    max_cells: int) -> ForwardResult:
    """Forward over the request's reported window in bounded tiles.

    Tiles still tile the whole output domain to keep the budget honest, but
    only outputs inside the half-open reported window are recorded.  That is
    how a narrower reported window stops exposing unneeded rows.
    """

    grid = TileGrid(request, kernel.shape, max_cells, sheet.shape)
    outputs: dict[tuple[int, int, int], float] = {}
    blocked: dict[tuple[int, int], frozenset[str]] = {}
    counts: dict[tuple[int, int, int], int] = {}
    real = 0
    for tile in grid:
        scan = build_scan(sheet, request, tile, kernel)
        real += scan.real_references()
        for key, n in scan.reference_counts().items():
            counts[key] = counts.get(key, 0) + n
        for i, r in enumerate(scan.outs[0].tolist()):
            for j, c in enumerate(scan.outs[1].tolist()):
                if not _in_window(request, r, c):
                    continue
                blocked[(r, c)] = scan.blocked_by[i * tile.ncols + j]
                for gi, g in enumerate(scan.groups):
                    outputs[(r, c, g)] = float(scan.forward[i, j, gi])
    unique = set(counts)
    return ForwardResult(outputs, blocked, len(grid), grid.workspace_cells,
                         len(unique), real, counts)


@dataclass
class BackwardResult:
    dinput: np.ndarray
    dkernel: np.ndarray
    real_references: int
    unique_references: int
    skipped_blocked: tuple[tuple[int, int, int], ...]


def backward_request(sheet: Sheet, request: RequestSpec, kernel: KernelSpec,
                     douts: dict[tuple[int, int, int], float], max_cells: int,
                     strict: bool = True) -> BackwardResult:
    """Both adjoints over the whole domain from per-output ``dout`` values.

    ``douts`` maps ``(row, col, group)`` to the aggregated loss gradient.  If
    ``strict`` (default), a dout for an exposure-blocked output is an error:
    gradients may not flow through outputs whose inputs were never exposed.
    With ``strict=False`` those contributions are skipped and reported.
    """

    grid = TileGrid(request, kernel.shape, max_cells, sheet.shape)
    dinput = np.zeros(sheet.shape, dtype=np.float64)
    dphysical = np.zeros(len(kernel.physical), dtype=np.float64)
    real = 0
    unique: set[tuple[int, int, int]] = set()
    skipped: list[tuple[int, int, int]] = []
    for tile in grid:
        scan = build_scan(sheet, request, tile, kernel)
        real += scan.real_references()
        unique.update(scan.reference_counts())
        dout = np.zeros((tile.nrows, tile.ncols, len(scan.groups),), dtype=np.float64)
        for i, r in enumerate(scan.outs[0].tolist()):
            for j, c in enumerate(scan.outs[1].tolist()):
                for gi, g in enumerate(scan.groups):
                    key = (r, c, g)
                    if key not in douts:
                        continue
                    if scan.blocked[i, j] and scan.blocked_by[i * tile.ncols + j]:
                        if strict:
                            deps = scan.blocked_by[i * tile.ncols + j]
                            raise BlockedByExposure(
                                f"output {key} depends on unexposed strips {sorted(deps)}")
                        skipped.append(key)
                        continue
                    dout[i, j, gi] = douts[key]
        input_adjoint_scatter(scan, dout, dinput)
        kernel_adjoint(scan, dout, dphysical)
    return BackwardResult(dinput, dphysical, real, len(unique), tuple(skipped))


def verify_adjoint_routes(sheet: Sheet, request: RequestSpec, kernel: KernelSpec,
                          douts: dict[tuple[int, int, int], float],
                          max_cells: int) -> "AdjointCheck":
    """Run both routes over all tiles and require exact per-array agreement."""

    grid = TileGrid(request, kernel.shape, max_cells, sheet.shape)
    d_a = np.zeros(sheet.shape, dtype=np.float64)
    d_b = np.zeros_like(d_a)
    k_a = np.zeros(len(kernel.physical), dtype=np.float64)
    k_b = np.zeros_like(k_a)
    for tile in grid:
        scan = build_scan(sheet, request, tile, kernel)
        dout = np.zeros((tile.nrows, tile.ncols, len(scan.groups)), dtype=np.float64)
        for i, r in enumerate(scan.outs[0].tolist()):
            for j, c in enumerate(scan.outs[1].tolist()):
                if scan.blocked[i, j]:
                    continue
                for gi, g in enumerate(scan.groups):
                    dout[i, j, gi] = douts.get((r, c, g), 0.0)
        input_adjoint_scatter(scan, dout, d_a)
        input_adjoint_by_reference(scan, dout, d_b)
        kernel_adjoint(scan, dout, k_a)
        k_b += kernel_adjoint_by_alias(scan, dout, len(kernel.physical))
    agree = bool(
        np.array_equal(d_a, d_b)
        and np.array_equal(k_a, k_b)
    )
    return AdjointCheck(d_a, d_b, k_a, k_b, agree)


@dataclass(frozen=True)
class AdjointCheck:
    dinput: np.ndarray
    dinput_by_reference: np.ndarray
    dkernel: np.ndarray
    dkernel_by_alias: np.ndarray
    agree: bool


class BlockedByExposure(RuntimeError):
    """Raised when a gradient would flow through a never-exposed strip."""
