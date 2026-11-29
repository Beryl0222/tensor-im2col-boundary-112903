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
