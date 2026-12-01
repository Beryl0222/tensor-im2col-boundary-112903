"""Tests for the tiled coil convolution, both adjoints, and the batch ledger."""

from __future__ import annotations

import dataclasses
import unittest
from pathlib import Path

import numpy as np

from roll_tensor import (BatchError, ContextMismatch, Ledger, Sheet, Tile,
                         backward_request, build_scan, forward_request,
                         logical_tiles, verify_adjoint_routes)
from roll_tensor.exchange import Bundle, Strip, load_bundle
from roll_tensor.geom import map_axis
from roll_tensor.reference import reference_forward


HERE = Path(__file__).resolve().parents[1]
BUNDLE_PATH = HERE / "inputs" / "exchange.json"


def load():
    return load_bundle(BUNDLE_PATH)


def dense(bundle, request):
    sheet = Sheet(bundle, request.available)
    return sheet, sheet.exposed_data()


def douts_for(outputs, salt=0):
    return {k: float((k[0] + k[1] + k[2] + salt) % 5 - 2)
            for k, v in outputs.items() if not np.isnan(v)}


class GeometryTests(unittest.TestCase):
    def test_axis_rules_preserve_repeats(self):
        clamp, real = map_axis(np.array([-3, -1, 0, 4, 9]), 5, "clamp")
        self.assertEqual(sorted(set(clamp[real].tolist())), [0, 4])
        periodic, real = map_axis(np.array([-3, -1, 4, 8]), 4, "periodic")
        self.assertEqual(periodic.tolist(), [1, 3, 0, 0])
        self.assertTrue(real.all())
        zero, real = map_axis(np.array([-1, 0, 6]), 5, "zero")
        self.assertEqual(real.tolist(), [False, True, False])

    def test_tiles_are_bounded_and_cover_once(self):
        bundle = load()
        for request in bundle.requests.values():
            grid_tiles = logical_tiles(bundle.kernel.shape, request.step,
                                       bundle.shape, bundle.limits.workspace_cells)
            self.assertLessEqual(max(t.cells for t in grid_tiles),
                                 bundle.limits.workspace_cells)
            seen = set()
            for tile in grid_tiles:
                for out in tile.outputs():
                    self.assertNotIn(out, seen, "tile coverage overlaps")
                    seen.add(out)
            expected = ((bundle.shape[0] - 1) // request.step[0] + 1) * \
                       ((bundle.shape[1] - 1) // request.step[1] + 1)
            self.assertEqual(len(seen), expected)


class ForwardTests(unittest.TestCase):
    def test_forward_matches_dense_reference_all_requests(self):
        bundle = load()
        for request in bundle.requests.values():
            with self.subTest(request=request.id):
                sheet, data = dense(bundle, request)
                ref = reference_forward(data, request, bundle.kernel)
                result = forward_request(sheet, request, bundle.kernel,
                                         bundle.limits.workspace_cells)
                r0, c0, r1, c1 = request.window
                for key, value in ref.items():
                    if not (r0 <= key[0] < r1 and c0 <= key[1] < c1):
                        continue
                    got = result.outputs[key]
                    if np.isnan(value):
                        self.assertTrue(np.isnan(got))
                    else:
                        self.assertAlmostEqual(got, value, places=12)

    def test_tiling_does_not_change_values(self):
        bundle = load()
        request = bundle.request("roll-v1")
        sheet = Sheet(bundle, request.available)
        whole = forward_request(sheet, request, bundle.kernel, 10_000)
        tiny = forward_request(sheet, request, bundle.kernel, 1)
        self.assertGreater(tiny.tiles, whole.tiles)
        for key, value in whole.outputs.items():
            if np.isnan(value):
                self.assertTrue(np.isnan(tiny.outputs[key]))
            else:
                self.assertEqual(tiny.outputs[key], value)

    def test_periodic_roll_counts_repeated_references(self):
        bundle = load()
        request = bundle.request("roll-v2")
        sheet = Sheet(bundle, request.available)
        result = forward_request(sheet, request, bundle.kernel,
                                 bundle.limits.workspace_cells)
        # column 3 receives several periodic wraps; count > 1 proves repeats kept.
        repeats = [n for (g, r, c), n in result.reference_counts.items() if n > 1]
        self.assertTrue(repeats)
        self.assertLess(result.unique_references, result.real_references)

    def test_unexposed_strip_is_not_zero_padding(self):
        bundle = load()
        request = bundle.request("roll-v1")
        sheet = Sheet(bundle, {"upper", "lower"})
        result = forward_request(sheet, request, bundle.kernel, 4)
        self.assertIn("mid", result.blocked[(1, 2)])
        self.assertTrue(np.isnan(result.outputs[(1, 2, 0)]))
        # A zero-boundary request only pads true zeros; that never blocks.
        zero_request = bundle.request("clean")
        zero_sheet = Sheet(bundle, {"upper", "mid", "lower"})
        zero_result = forward_request(zero_sheet, zero_request, bundle.kernel, 4)
        self.assertFalse(any(zero_result.blocked.values()))


class TrueZeroTests(unittest.TestCase):
    def test_true_zero_has_no_input_adjoint(self):
        """Zero-rule padding is a constant: no gradient lands on any input."""
        bundle = load()
        request = bundle.request("clean")  # row axis uses true zero padding
        sheet = Sheet(bundle, request.available)
        forward = forward_request(sheet, request, bundle.kernel,
                                  bundle.limits.workspace_cells)
        douts = douts_for(forward.outputs)
        result = backward_request(sheet, request, bundle.kernel, douts, 4,
                                  strict=False)
        # The row-0 clamp-free top padding uses no pixel; finite difference over
        # the row that the window centres on confirms the same numbers.
        data = sheet.exposed_data()
        eps = 1e-6

        def loss(arr):
            vals = reference_forward(arr, request, bundle.kernel)
            return sum(douts[k] * vals[k] for k in douts)

        for c in range(sheet.shape[1]):
            for g in range(sheet.shape[2]):
                up, down = data.copy(), data.copy()
                up[0, c, g] += eps
                down[0, c, g] -= eps
                numeric = (loss(up) - loss(down)) / (2 * eps)
                self.assertLess(abs(result.dinput[0, c, g] - numeric), 1e-7)


class AdjointTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load()

    def test_input_adjoint_matches_finite_difference(self):
        bundle, request = self.bundle, self.bundle.request("roll-v1")
        sheet, data = dense(bundle, request)
        base = reference_forward(data, request, bundle.kernel)
        douts = douts_for(base)
        result = backward_request(sheet, request, bundle.kernel, douts, 4,
                                  strict=False)
        eps = 1e-6

        def loss(arr):
            vals = reference_forward(arr, request, bundle.kernel)
            return sum(douts[k] * vals[k] for k in douts)

        numeric = np.zeros(sheet.shape)
        for r in range(sheet.shape[0]):
            for c in range(sheet.shape[1]):
                for g in range(sheet.shape[2]):
                    if np.isnan(data[r, c, g]):
                        continue
                    up, down = data.copy(), data.copy()
                    up[r, c, g] += eps
                    down[r, c, g] -= eps
                    numeric[r, c, g] = (loss(up) - loss(down)) / (2 * eps)
        err = np.nanmax(np.abs(result.dinput - numeric))
        self.assertLess(err, 1e-6)

    def test_kernel_adjoint_matches_finite_difference(self):
        bundle, request = self.bundle, self.bundle.request("roll-v2")
        sheet, data = dense(bundle, request)
        douts = douts_for(reference_forward(data, request, bundle.kernel))
        result = backward_request(sheet, request, bundle.kernel, douts, 4,
                                  strict=False)
        eps = 1e-6
        numeric = np.zeros(len(bundle.kernel.physical))

        def loss(physical):
            kernel = dataclasses.replace(bundle.kernel, physical=tuple(physical))
            vals = reference_forward(data, request, kernel)
            return sum(douts[k] * vals[k] for k in douts if not np.isnan(vals[k]))

        for i in range(len(numeric)):
            up = list(bundle.kernel.physical)
            down = list(up)
            up[i] += eps
            down[i] -= eps
            numeric[i] = (loss(up) - loss(down)) / (2 * eps)
        np.testing.assert_allclose(result.dkernel, numeric, atol=1e-6)

    def test_both_adjoint_routes_agree_exactly(self):
        bundle = self.bundle
        for request_id in ("roll-v1", "roll-v2", "clean"):
            with self.subTest(request=request_id):
                request = bundle.request(request_id)
                sheet = Sheet(bundle, request.available)
                forward = reference_forward(sheet.exposed_data(), request, bundle.kernel)
                check = verify_adjoint_routes(sheet, request, bundle.kernel,
                                              douts_for(forward), 4)
                self.assertTrue(check.agree)
                self.assertTrue(np.array_equal(check.dinput,
                                               check.dinput_by_reference))
                self.assertTrue(np.array_equal(check.dkernel,
                                               check.dkernel_by_alias))

    def test_alias_slots_share_physical_weight(self):
        bundle = self.bundle
        kernel = bundle.kernel
        # group 0 has duplicate logical slots -> fewer physical weights than slots
        self.assertLess(len(set(kernel.aliases[0])), kernel.nslots)
        sheet = Sheet(bundle, bundle.request("roll-v2").available)
        result = backward_request(sheet, bundle.request("roll-v2"), kernel,
                                  douts_for(reference_forward(
                                      sheet.exposed_data(),
                                      bundle.request("roll-v2"), kernel)), 4,
                                  strict=False)
        self.assertEqual(result.dkernel.shape, (len(kernel.physical),))

    def test_opted_scan_builds_single_output_deps(self):
        bundle = self.bundle
        request = bundle.request("roll-v1")
        sheet = Sheet(bundle, {"upper", "lower"})
        scan = build_scan(sheet, request, Tile(1, 2, 2, 3, request.step), bundle.kernel)
        self.assertEqual(scan.blocked_by[0], frozenset({"mid"}))
        scan_ok = build_scan(sheet, request, Tile(0, 0, 1, 1, request.step), bundle.kernel)
        self.assertEqual(scan_ok.blocked_by[0], frozenset())


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load()

    def test_batch_registers_required_heads_and_waits(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        self.assertEqual(batch.required_outputs,
                         {(0, 0, 0), (1, 2, 0), (1, 3, 0), (2, 3, 1)})
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        table = ledger.status_table(batch)
        self.assertEqual([r["identity"] for r in table["ready"]], [("crack", 0, 0, 0)])
        self.assertIn("mid", table["waiting"][0]["waiting_on"])
        self.assertFalse(batch.forward_is_complete())

    def test_resend_same_identity_counts_once(self):
        ledger = Ledger(self.bundle, available={"upper", "mid", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        status = batch.identity_status(("crack", 1, 2, 0))
        self.assertTrue(status.accepted)
        self.assertEqual(status.sources, ("inside", "seam"))
        self.assertAlmostEqual(status.value, -0.5)
        douts, _ = batch.aggregate_douts()
        # (1,2,0) also carries the independent shade head (value 2), summed.
        self.assertAlmostEqual(douts[(1, 2, 0)], 1.5)
        self.assertAlmostEqual(douts[(0, 0, 0)], 1.0)  # crack only, counted once

    def test_identical_resend_is_idempotent(self):
        ledger = Ledger(self.bundle, available={"upper", "mid", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        # Replaying the same numeric evidence must not change the ledger.
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        status = batch.identity_status(("crack", 1, 2, 0))
        self.assertEqual(status.sources, ("inside", "seam"))
        self.assertAlmostEqual(batch.aggregate_douts()[0][(1, 2, 0)], 1.5)

    def test_independent_heads_are_summed_per_output(self):
        ledger = Ledger(self.bundle, available={"upper", "mid", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        douts, _ = batch.aggregate_douts()
        # crack and shade at (1,2,0) are independent heads, so both appear.
        self.assertEqual(set(douts), {(0, 0, 0), (1, 2, 0), (1, 3, 0), (2, 3, 1)})
        self.assertEqual(batch.local_gradients()["shade"][(1, 2, 0)], 2.0)

    def test_dispute_keeps_basis_blocks_gate_and_reesolves(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        ledger.select_version("disputed")
        ledger.contribute_from_bundle(batch, {"manual"})
        self.assertIn(("crack", 1, 2, 0), batch.dispute_report())
        basis = batch.source_basis(("crack", 1, 2, 0))
        self.assertEqual(basis["inside"][0]["value"], -0.5)
        self.assertEqual(basis["manual"][0]["value"], 0.5)
        self.assertNotIn((1, 2, 0), batch.aggregate_douts()[0])
        with self.assertRaises(BatchError):
            batch.sealed_physical_gradients()
        # Diagnostics remain readable while disputed.
        features = batch.independent_features()
        self.assertTrue(np.isnan(features[(1, 2, 0)]))
        self.assertIn("crack", batch.local_gradients())
        # Withdrawing the conflicting source restores the identity; it still
        # waits on exposure, so it is not yet optimizable but is undisputed.
        ledger.select_version("initial")
        self.assertEqual(batch.dispute_report(), {})
        status = batch.identity_status(("crack", 1, 2, 0))
        self.assertFalse(status.disputed)
        self.assertEqual(status.value, -0.5)
        ledger.complete_batch_on(batch, "roll-v2")
        self.assertTrue(batch.identity_status(("crack", 1, 2, 0)).accepted)

    def test_late_strip_completes_same_context(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        self.assertFalse(batch.forward_is_complete())
        ledger.complete_batch_on(batch, "roll-v2")
        self.assertTrue(batch.forward_is_complete())
        self.assertTrue(batch.all_ready())
        dinput, dkernel = batch.sealed_physical_gradients()
        self.assertEqual(dinput.shape, self.bundle.shape)
        self.assertEqual(dkernel.shape, (len(self.bundle.kernel.physical),))

    def test_changed_step_is_a_new_context(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        with self.assertRaises(ContextMismatch):
            ledger.complete_batch_on(batch, "clean")

    def test_optimizer_consumes_once_and_only_after_acceptance(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        with self.assertRaises(BatchError):
            batch.sealed_physical_gradients()  # still waiting on mid
        ledger.complete_batch_on(batch, "roll-v2")
        batch.sealed_physical_gradients()
        with self.assertRaises(BatchError):
            batch.sealed_physical_gradients()  # consumed once

    def test_cell_report_marks_exposure_and_heads(self):
        ledger = Ledger(self.bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        ledger.contribute_from_bundle(batch, {"inside", "seam"})
        report = batch.cell_report()
        self.assertIn("mid", report[(1, 2, 0)]["blocked_by_exposure"])
        self.assertFalse(report[(1, 2, 0)]["forward_reliable"])
        self.assertTrue(report[(0, 0, 0)]["heads"]["crack"] == "ready")
        self.assertFalse(report[(0, 0, 0)]["gradient_allowed"])  # others wait

    def test_boundary_change_rejected_even_if_strips_match(self):
        bundle = self.bundle
        request = bundle.request("roll-v1")
        changed = dataclasses.replace(request, boundary=("zero", "periodic"))
        ledger = Ledger(bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        with self.assertRaises(ContextMismatch):
            batch.context.check(changed, bundle.kernel.fingerprint())

    def test_kernel_change_rejected(self):
        bundle = self.bundle
        ledger = Ledger(bundle, available={"upper", "lower"}, max_cells=4)
        batch = ledger.start_batch("surface-pass")
        new_kernel = dataclasses.replace(bundle.kernel,
                                         physical=(0,) * len(bundle.kernel.physical))
        with self.assertRaises(ContextMismatch):
            batch.context.check(bundle.request("roll-v2"), new_kernel.fingerprint())


class LargeShapeTests(unittest.TestCase):
    def test_workspace_budget_on_large_shape(self):
        bundle = load()
        rows, cols, channels = bundle.limits.large_shape
        tiles = logical_tiles(bundle.kernel.shape, bundle.request("clean").step,
                              (rows, cols, channels), bundle.limits.workspace_cells)
        self.assertLessEqual(max(t.cells for t in tiles), bundle.limits.workspace_cells)
        expected = ((rows - 1) // 2 + 1) * (cols - 1 + 1)
        self.assertEqual(sum(t.cells for t in tiles), expected)
        # Full im2col would be expected * kernel slots, which we never hold.

    def test_synthetic_large_forward_stays_bounded(self):
        bundle = load()
        rows, cols, channels = bundle.limits.large_shape
        strips = (Strip("upper", 0, rows // 2, 11), Strip("lower", rows // 2, rows, 12))
        big = Bundle(shape=(rows, cols, channels), strips=strips,
                     kernel=bundle.kernel, requests=bundle.requests,
                     limits=bundle.limits, train_batches={}, contributions=(),
                     versions={})
        request = bundle.request("clean")
        sheet = Sheet(big, {"upper", "lower"})
        budget = bundle.limits.workspace_cells
        result = forward_request(sheet, request, big.kernel, budget)
        self.assertLessEqual(result.workspace_cells, budget)
        self.assertGreater(result.tiles, bundle.limits.large_shape[1] // 2)
        # A capstone: sampling still equals the dense reference for the corner.
        # Only outputs whose windows stay inside that slice are compared; periodic
        # column wrapping would otherwise differ from the full 4001-wide sheet.
        slice_data = sheet.exposed_data()[0:6, 0:8]
        ref = reference_forward(slice_data, request, big.kernel)
        r0, c0, r1, c1 = request.window
        for (r, c, g), value in ref.items():
            if not (r0 <= r < r1 and c0 <= c < c1):
                continue
            if r >= 3 or c < 2 or c >= 6:
                continue
            got = result.outputs[(r, c, g)]
            if np.isnan(value):
                self.assertTrue(np.isnan(got))
            else:
                self.assertAlmostEqual(got, value, places=12)


class BundleDrivenTests(unittest.TestCase):
    """The project must re-run after changing shape, boundary or window."""

    def test_changed_window_changes_blocking(self):
        bundle = load()
        request = bundle.request("roll-v1")
        narrow = dataclasses.replace(request, window=(0, 0, 1, 1))
        wide = dataclasses.replace(request, window=(0, 0, 5, 4))
        sheet = Sheet(bundle, {"upper", "lower"})
        narrow_result = forward_request(sheet, narrow, bundle.kernel, 4)
        wide_result = forward_request(sheet, wide, bundle.kernel, 4)
        # A wider reported window reaches rows the missing strip owns.
        self.assertFalse(any(narrow_result.blocked.values()))
        self.assertTrue(any(wide_result.blocked.values()))

    def test_cli_batch_and_forward_run(self):
        import subprocess
        import sys
        root = HERE
        out = subprocess.run(
            [sys.executable, "-m", "roll_tensor.cli", "batch",
             "--batch", "surface-pass"],
            cwd=root, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('"accepted": true', out.stdout)
        fwd = subprocess.run(
            [sys.executable, "-m", "roll_tensor.cli", "forward",
             "--request", "roll-v1"],
            cwd=root, capture_output=True, text=True)
        self.assertEqual(fwd.returncode, 0, fwd.stderr)
        self.assertIn('"tiles"', fwd.stdout)


if __name__ == "__main__":
    unittest.main()
