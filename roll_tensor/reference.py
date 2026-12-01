"""Independent dense reference for cross-checking the chunked path.

This deliberately ignores tiling: it walks each logical output, builds its
window by indexing the supplied array, and accumulates.  It never builds a
full-sheet ``im2col`` matrix -- it gathers one window at a time -- so it is a
usable verification tool even on large sheets.  The real training path is
:func:`roll_tensor.geom.forward_request`, which shares the same definition.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .exchange import KernelSpec, RequestSpec
from .geom import _centre, map_axis


def reference_forward(data: np.ndarray, request: RequestSpec, kernel: KernelSpec,
                      unexposed_rows: Mapping[int, bool] | None = None
                      ) -> dict[tuple[int, int, int], float]:
    """Forward values from an explicit ``(rows, cols, channels)`` array.

    ``unexposed_rows`` marks rows whose values are unknown; such outputs are
    NaN.  A row is NaN in ``data`` for the same effect when the mapping is
    clamp/periodic.
    """

    rows, cols, _channels = data.shape
    kh, kw = kernel.shape
    cr, cc = _centre(kh), _centre(kw)
    step_r, step_c = request.step
    dil_r, dil_c = request.dilation
    row_rule, col_rule = request.boundary
    out_rows = (rows - 1) // step_r + 1
    out_cols = (cols - 1) // step_c + 1
    result: dict[tuple[int, int, int], float] = {}
    for r in range(out_rows):
        for c in range(out_cols):
            for g in range(kernel.ngroups):
                acc = 0.0
                blocked = False
                aliases = kernel.aliases[g]
                for kr in range(kh):
                    raw_r = r * step_r + (kr - cr) * dil_r
                    src_r, real_r = map_axis(np.array([raw_r]), rows, row_rule)
                    src_r = int(src_r[0])
                    for kc in range(kw):
                        raw_c = c * step_c + (kc - cc) * dil_c
                        src_c, real_c = map_axis(np.array([raw_c]), cols, col_rule)
                        src_c = int(src_c[0])
                        if not (bool(real_r[0]) and bool(real_c[0])):
                            continue  # true zero constant, no input reference
                        value = data[src_r, src_c, g]
                        if unexposed_rows and unexposed_rows.get(src_r, False):
                            blocked = True
                            continue
                        if np.isnan(value):
                            blocked = True
                            continue
                        acc += kernel.physical[aliases[kr * kw + kc]] * float(value)
                result[(r, c, g)] = float("nan") if blocked else acc
    return result
