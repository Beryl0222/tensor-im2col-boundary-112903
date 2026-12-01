#!/usr/bin/env python3
"""Command-line front end: run a bundle's forward/backward and batch ledger.

Examples:

    python3 -m roll_tensor.cli forward --request roll-v1
    python3 -m roll_tensor.cli backward --request roll-v1
    python3 -m roll_tensor.cli batch --batch surface-pass
    python3 -m roll_tensor.cli batch --batch surface-pass --dispute
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .exchange import load_bundle
from .geom import backward_request, forward_request, verify_adjoint_routes
from .ledger import BatchError, Ledger


def _bundle(args):
    bundle = load_bundle(args.bundle)
    budget = args.budget or bundle.limits.workspace_cells
    if budget is None:
        raise SystemExit("no workspace budget in the bundle; pass --budget")
    return bundle, int(budget)


def _print_forward(bundle, budget, request_id):
    request = bundle.request(request_id)
    sheet_available = sorted(set(request.available))
    from .sheet import Sheet
    sheet = Sheet(bundle, sheet_available)
    result = forward_request(sheet, request, bundle.kernel, budget)
    row = {
        "request": request_id,
        "tiles": result.tiles,
        "workspace_cells": result.workspace_cells,
        "unique_references": result.unique_references,
        "real_references": result.real_references,
        "outputs": {str(k): (None if np.isnan(v) else round(v, 6))
                    for k, v in sorted(result.outputs.items())},
        "blocked": {str(k): sorted(v) for k, v in sorted(result.blocked.items()) if v},
    }
    print(json.dumps(row, indent=2, ensure_ascii=False))


def _print_backward(bundle, budget, request_id):
    from .sheet import Sheet
    request = bundle.request(request_id)
    sheet = Sheet(bundle, sorted(request.available))
    forward = forward_request(sheet, request, bundle.kernel, budget)
    douts = {k: 1.0 for k, v in forward.outputs.items() if not np.isnan(v)}
    check = verify_adjoint_routes(sheet, request, bundle.kernel, douts, budget)
    result = backward_request(sheet, request, bundle.kernel, douts, budget, strict=False)
    print(json.dumps({
        "request": request_id,
        "routes_agree": check.agree,
        "input_adjoint_sum": float(result.dinput.sum()),
        "physical_kernel_adjoint": [round(float(v), 6) for v in result.dkernel],
        "skipped_blocked": len(result.skipped_blocked),
    }, indent=2))


def _print_batch(bundle, budget, batch_id, dispute):
    ledger = Ledger(bundle, max_cells=budget)
    batch = ledger.start_batch(batch_id)
    ledger.contribute_from_bundle(batch)
    if dispute and batch.spec.may_complete_on:
        # Bring in only the extra (conflicting) source, not a second copy.
        ledger.select_version("disputed")
        ledger.contribute_from_bundle(batch, {"manual"})
    if batch.spec.may_complete_on:
        try:
            ledger.complete_batch_on(batch, batch.spec.may_complete_on)
        except Exception as exc:  # noqa: BLE001 - surfaced to the operator
            print(f"completion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    table = ledger.status_table(batch)
    report = {
        "batch": batch_id,
        "required_outputs": sorted(batch.required_outputs),
        "status": {k: [r["identity"] for r in v] for k, v in table.items()},
        "dispute_basis": {str(k): v for k, v in batch.dispute_report().items()},
        "cells": {str(k): v for k, v in batch.cell_report().items()},
    }
    try:
        dinput, dkernel = batch.sealed_physical_gradients()
        report["optimizer"] = {"accepted": True,
                               "physical_kernel_adjoint": [round(float(v), 6) for v in dkernel]}
    except BatchError as exc:
        report["optimizer"] = {"accepted": False, "reason": str(exc)}
    print(json.dumps(report, indent=2, ensure_ascii=False, default=list))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="roll_tensor")
    parser.add_argument("--bundle", default="inputs/exchange.json")
    parser.add_argument("--budget", type=int, default=None,
                        help="workspace logical-cell budget (defaults to bundle)")
    sub = parser.add_subparsers(dest="command", required=True)
    fwd = sub.add_parser("forward")
    fwd.add_argument("--request", required=True)
    bwd = sub.add_parser("backward")
    bwd.add_argument("--request", required=True)
    bch = sub.add_parser("batch")
    bch.add_argument("--batch", required=True)
    bch.add_argument("--dispute", action="store_true")
    args = parser.parse_args(argv)
    bundle, budget = _bundle(args)
    if args.command == "forward":
        _print_forward(bundle, budget, args.request)
    elif args.command == "backward":
        _print_backward(bundle, budget, args.request)
    else:
        _print_batch(bundle, budget, args.batch, args.dispute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
