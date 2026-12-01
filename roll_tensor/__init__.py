"""CPU capabilities for the coil boundary tensor exchange.

Public surface:

* :func:`roll_tensor.exchange.load_bundle` -- parse the declarative bundle.
* :class:`roll_tensor.sheet.Sheet` -- seed-derived strips + exposure.
* :func:`roll_tensor.geom.forward_request` -- tiled forward, no full im2col.
* :func:`roll_tensor.geom.backward_request` -- input + physical-kernel adjoints.
* :func:`roll_tensor.geom.verify_adjoint_routes` -- both adjoint routes agree.
* :class:`roll_tensor.ledger.Ledger` -- batches, versions, disputes, the gate.
"""

from .exchange import Bundle, Entry, KernelSpec, RequestSpec, TrainBatchSpec, load_bundle
from .geom import (AdjointCheck, BackwardResult, BlockedByExposure, ForwardResult,
                   backward_request, build_scan, forward_request,
                   input_adjoint_by_reference, input_adjoint_scatter,
                   kernel_adjoint, kernel_adjoint_by_alias,
                   map_axis, verify_adjoint_routes)
from .ledger import (BatchError, ContextMismatch, ForwardContext, IdentityStatus,
                     Ledger, TrainingBatch)
from .sheet import Sheet, Tile, TileGrid, logical_tiles, strip_values

__all__ = [
    "AdjointCheck", "BackwardResult", "BatchError", "BlockedByExposure", "Bundle",
    "ContextMismatch", "Entry", "ForwardContext", "ForwardResult", "IdentityStatus",
    "KernelSpec", "Ledger", "RequestSpec", "Sheet", "Tile", "TileGrid",
    "TrainBatchSpec", "TrainingBatch", "backward_request", "build_scan",
    "forward_request", "input_adjoint_by_reference", "input_adjoint_scatter",
    "kernel_adjoint", "kernel_adjoint_by_alias", "load_bundle", "logical_tiles",
    "map_axis", "strip_values", "verify_adjoint_routes",
]
