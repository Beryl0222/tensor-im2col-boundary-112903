"""Coil sheet: strip generation, availability, and logical tile geometry.

Rows of a strip are generated from that strip's NumPy ``default_rng`` seed:
integers in [-16, 17) over (row, col, channel), divided by 8.  A row not
covered by an exposed strip is *unknown*, never silently zero -- true zero
padding and missing exposure are different things throughout this package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .exchange import Bundle, RequestSpec, Strip


def strip_values(strip: Strip, shape: tuple[int, int, int]) -> np.ndarray:
    """All physical values of a strip, from its one seed, row-major.

    Convenient for tests and small strips.  The tiled paths use
    :class:`StripStore`, which produces the same values one row at a time.
    """

    rng = np.random.default_rng(strip.seed)
    draw = rng.integers(low=-16, high=17, size=(strip.nrows, shape[1], shape[2]))
    return draw.astype(np.float64) / 8.0


class StripStore:
    """Stream a strip's values row by row without keeping the whole strip.

    NumPy's ``default_rng`` is a single sequential stream, so generating one
    row per ``integers`` call yields exactly the same values as one big call.
    Only requested rows are cached, bounded by ``limit``; a request for an old
    evicted row restarts the stream and regenerates forward.  Peak memory is
    ``limit`` rows, never a full-sheet ``im2col`` expansion.
    """

    def __init__(self, strip: Strip, shape: tuple[int, int, int],
                 limit: int = 64):
        self.strip = strip
        self.cols = int(shape[1])
        self.channels = int(shape[2])
        self.limit = max(1, int(limit))
        self._reset()

    def _reset(self) -> None:
        self._rng = np.random.default_rng(self.strip.seed)
        self._next = 0
        self._cache: dict[int, np.ndarray] = {}

    def rows(self, local_rows: Iterable[int], col0: int = 0,
             col1: int | None = None) -> dict[int, np.ndarray]:
        """Return requested local rows sliced to ``[col0, col1)``.

        A full-width row is generated once and cached, so the traversal order
        (which advances rows monotonically) never restarts the RNG stream for
        a new column span.  Only ``limit`` full rows are held; older evicted
        rows restart and regenerate forward.  Peak memory is
        ``limit * cols * channels``, never a full-sheet im2col expansion.
        """

        col1 = self.cols if col1 is None else col1
        col0, col1 = max(0, int(col0)), min(self.cols, int(col1))
        need = sorted({int(r) for r in local_rows})
        missing = [r for r in need if r not in self._cache]
        if missing and min(missing) < self._next:
            self._reset()
        target = max(need) if need else -1
        while self._next <= target:
            row = self._rng.integers(low=-16, high=17,
                                     size=(1, self.cols, self.channels))
            self._cache[self._next] = row[0].astype(np.float64) / 8.0
            self._next += 1
            if len(self._cache) > self.limit:
                evictable = [k for k in self._cache if k not in need]
                if evictable:
                    del self._cache[evictable[0]]
        return {r: self._cache[r][col0:col1, :] for r in need if r in self._cache}


class Sheet:
    """A sheet plus the set of currently exposed strips.

    ``available`` names exposed strip ids.  Unknown rows raise on read instead
    of returning zero so a not-yet-exposed strip cannot masquerade as a true
    zero extension.
    """

    def __init__(self, bundle: Bundle, available: Iterable[str] | None = None):
        self.bundle = bundle
        self.shape = bundle.shape
        self.strips = bundle.strips
        known = {s.id for s in self.strips}
        if available is None:
            available = known
        unknown = set(available) - known
        if unknown:
            raise KeyError(f"unknown strips: {sorted(unknown)}")
        self.available = frozenset(available)
        self._by_id = {s.id: s for s in self.strips}
        self._cache: dict[str, np.ndarray] = {}
        self._stores: dict[str, StripStore] = {}
        self._row_limit = 64
        self._row_cover: dict[int, Strip | None] = {
            row: self.strip_for_row(row) for row in range(self.shape[0])
        }

    # -- availability ---------------------------------------------------
    def strip_for_row(self, row: int) -> Strip | None:
        cover = self.__dict__.get("_row_cover")
        if cover is not None and 0 <= row < self.shape[0]:
            return cover[row]
        for strip in self.strips:
            if strip.covers(row):
                return strip
        return None

    def expose(self, strip_id: str) -> None:
        if strip_id not in self._by_id:
            raise KeyError(f"unknown strip {strip_id!r}")
        self.available = self.available | {strip_id}

    def withdraw(self, strip_id: str) -> None:
        self.available = self.available - {strip_id}

    def row_exposed(self, row: int) -> bool:
        if not 0 <= row < self.shape[0]:
            return False
        strip = self.strip_for_row(row)
        return strip is not None and strip.id in self.available

    def exposed_rows(self) -> list[int]:
        return [r for r in range(self.shape[0]) if self.row_exposed(r)]

    def missing_rows(self) -> list[int]:
        return [r for r in range(self.shape[0]) if not self.row_exposed(r)]

    # -- values --------------------------------------------------------
    def store(self, strip_id: str) -> StripStore:
        """A bounded row store for an exposed strip (no full-strip array)."""

        if strip_id not in self.available:
            raise KeyError(f"strip {strip_id!r} is not exposed")
        store = self._stores.get(strip_id)
        if store is None:
            store = StripStore(self._by_id[strip_id], self.shape, self._row_limit)
            self._stores[strip_id] = store
        return store

    def rows_window(self, strip_id: str, row0: int, row1: int,
                    col0: int, col1: int) -> tuple[np.ndarray, int, int]:
        """Gather ``[row0,row1) x [col0,col1)`` of a strip as a small patch."""

        strip = self._by_id[strip_id]
        lo = max(row0, strip.row_start)
        hi = min(row1, strip.row_end)
        local = [r - strip.row_start for r in range(lo, hi)]
        rows = self.store(strip_id).rows(local, col0, col1)
        if not local:
            return np.empty((0, 0, self.shape[2]), dtype=np.float64), lo, col0
        patch = np.stack([rows[r] for r in local], axis=0)
        return patch, lo, col0

    def strip_data(self, strip_id: str) -> np.ndarray:
        """Materialise a whole strip (tests/small sheets; bounded elsewhere)."""

        cached = self._cache.get(strip_id)
        if cached is None:
            if strip_id not in self.available:
                raise KeyError(f"strip {strip_id!r} is not exposed")
            strip = self._by_id[strip_id]
            rows = self.store(strip_id).rows(range(strip.nrows), 0, self.shape[1])
            cached = np.stack([rows[i] for i in range(strip.nrows)], axis=0)
            self._cache[strip_id] = cached
        return cached

    def exposed_data(self) -> np.ndarray:
        """A full-sheet array whose unknown rows are NaN (never silently zero)."""

        out = np.full(self.shape, np.nan, dtype=np.float64)
        for strip_id in sorted(self.available):
            strip = self._by_id[strip_id]
            out[strip.row_start:strip.row_end] = self.strip_data(strip_id)
        return out

    def value(self, row: int, col: int, ch: int) -> float:
        strip = self.strip_for_row(row)
        if strip is None or strip.id not in self.available:
            raise KeyError(
                f"row {row} is not exposed (strip {strip.id if strip else None!r})")
        local = {row - strip.row_start}
        return float(self.store(strip.id).rows(local, col, col + 1)[
            row - strip.row_start][0, ch])


def covered_window(sheet: Sheet, window: tuple[int, int, int, int]) -> bool:
    """True when every row of the half-open window is currently exposed."""

    r0, _, r1, _ = window
    return all(sheet.row_exposed(r) for r in range(max(0, r0), min(sheet.shape[0], r1)))


def opportunities(sheet: Sheet, strip_id: str,
                  window: tuple[int, int, int, int]) -> list[tuple[int, int, int]]:
    """Cells of ``window`` that hard-address ``strip_id`` (the repeated references)."""

    strip = next(s for s in sheet.strips if s.id == strip_id)
    r0, c0, r1, c1 = window
    lo = max(r0, strip.row_start, 0)
    hi = min(r1, strip.row_end, sheet.shape[0])
    c_lo = max(c0, 0)
    c_hi = min(c1, sheet.shape[1])
    return [(r, c, ch)
            for r in range(lo, hi)
            for c in range(c_lo, c_hi)
            for ch in range(sheet.shape[2])]


@dataclass(frozen=True)
class Tile:
    """A logical output tile; ``[row0,row1) x [col0,col1)`` in output space."""

    row0: int
    col0: int
    row1: int
    col1: int
    step: tuple[int, int]

    @property
    def nrows(self) -> int:
        return self.row1 - self.row0

    @property
    def ncols(self) -> int:
        return self.col1 - self.col0

    @property
    def cells(self) -> int:
        """Logical output cells in this tile."""

        return self.nrows * self.ncols

    def outputs(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.row0, self.row1)
                for c in range(self.col0, self.col1)]


def logical_tiles(kernel: tuple[int, int], step: tuple[int, int],
                  shape: tuple[int, int, int], max_cells: int) -> list[Tile]:
    """Split output space into tiles of at most ``max_cells`` logical cells.

    A full-sheet ``im2col`` would hold ``out_rows * out_cols`` cells; that is
    exactly the quantity the budget bounds, independently of kernel size.
    Tiles carry only ``Tile`` metadata (not patches), so the workspace is a
    pure count until a tile is actually evaluated.
    """

    if max_cells < 1:
        raise ValueError("tile budget must be at least one cell")
    rows, cols, _ = shape
    out_rows = (rows - 1) // step[0] + 1
    out_cols = (cols - 1) // step[1] + 1
    if out_cols <= max_cells:
        col_chunk = out_cols
        row_chunk = max(1, max_cells // out_cols)
    else:
        col_chunk = max_cells
        row_chunk = 1
    tiles: list[Tile] = []
    # Column band outer, row inner: row indices rise monotonically inside a
    # band, so the strip row store never rewinds mid-band.
    for c0 in range(0, out_cols, col_chunk):
        c1 = min(out_cols, c0 + col_chunk)
        for r0 in range(0, out_rows, row_chunk):
            r1 = min(out_rows, r0 + row_chunk)
            tiles.append(Tile(r0, c0, r1, c1, step))
    return tiles


class TileGrid:
    """Iterate logical output tiles under an explicit logical-cell budget."""

    def __init__(self, request: RequestSpec, kernel_shape: tuple[int, int],
                 max_cells: int, shape: tuple[int, int, int]):
        self.request = request
        self.kernel_shape = kernel_shape
        self.max_cells = int(max_cells)
        self.shape = shape
        self.tiles = logical_tiles(kernel_shape, request.step, shape, self.max_cells)

    @property
    def workspace_cells(self) -> int:
        return max((t.cells for t in self.tiles), default=0)

    def __iter__(self):
        return iter(self.tiles)

    def __len__(self) -> int:
        return len(self.tiles)
