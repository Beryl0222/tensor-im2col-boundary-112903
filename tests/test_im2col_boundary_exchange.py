from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        a, b, c = bundle["requests"]
        self.assertNotIn("mid", a["available"])
        self.assertIn("mid", b["available"])
        self.assertEqual(a["boundary"][1], "periodic")
        self.assertEqual(c["boundary"][0], "zero")
        self.assertEqual(bundle["shape"][1] % a["dilation"][1], 0)
        self.assertLess(len(set(bundle["kernel_aliases"][0])), np.prod(bundle["kernel_shape"]))
        self.assertTrue(set(bundle["kernel_aliases"][0]) & set(bundle["kernel_aliases"][1]))

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        inside, seam, manual = bundle["contributions"]
        self.assertEqual(inside["entries"][1], seam["entries"][0])
        self.assertEqual(inside["entries"][1][:-1], manual["entries"][0][:-1])
        self.assertNotEqual(inside["entries"][1][-1], manual["entries"][0][-1])
        self.assertEqual(seam["entries"][2][1:-1], seam["entries"][0][1:-1])
        self.assertNotEqual(seam["entries"][2][0], seam["entries"][0][0])
        first, ready, different = bundle["requests"]
        self.assertEqual(first["step"], ready["step"])
        self.assertEqual(first["boundary"], ready["boundary"])
        self.assertNotEqual(ready["step"], different["step"])
