"""Offline checks. Binary fixture tests also run when NumPy is installed."""

import csv
import importlib.util
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import launch

import tables


class Tables(unittest.TestCase):
    def test_exact_rank(self):
        counts = Counter({1: 50, 2: 49, 10: 1})
        self.assertEqual(tables.quantile(counts, 50), 1)
        self.assertEqual(tables.quantile(counts, 99), 2)

    def test_modified_histogram(self):
        row = tables.read("pairs")[0]
        hist = tables.read(row["job"])
        hist[0]["count"] = "0"
        with (
            patch.object(tables, "read", return_value=hist),
            self.assertRaises(ValueError),
        ):
            tables.check_histogram(row)

    def test_bad_block_total(self):
        row = tables.read("pairs")[0]
        blocks = [r for r in tables.read("pair_blocks") if r["job"] == row["job"]]
        blocks[0]["n"] = "0"
        with self.assertRaises(ValueError):
            tables.range_of_blocks(row, blocks)

    def test_schedules(self):
        for job in tables.read("jobs"):
            if job["job"] == "chain-full":
                continue
            mode, name = job["plan"].split()
            cfg = launch.plan(mode, name)
            self.assertEqual(cfg["hz"], int(job["hz"]))
            self.assertEqual(cfg["warm"], int(job["warm"]))
            if mode == "settings":
                self.assertEqual(cfg["n"], len(cfg["order"]) * cfg["block"])
                masks = {
                    int(row["mask"])
                    for row in tables.read("settings")
                    if row["job"] == job["job"]
                }
                self.assertEqual(set(cfg["order"]), masks)
            if mode == "pcie":
                arms = launch.COPIES[name][-1]
                for a in range(0, len(cfg["loads"]), len(arms)):
                    self.assertEqual(
                        sorted(cfg["loads"][a : a + len(arms)]), sorted(arms)
                    )

    def test_table_round_trip(self):
        tables.verify(tables.sections())

    def test_incomplete_or_stale_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.md"
            body = "<!-- test -->\n\noriginal\n\n<!-- /test -->"
            for doc in ("", body * 2, body.replace("original", "stale"), body[:-5]):
                with self.subTest(doc=doc), self.assertRaises(ValueError):
                    report.write_text(doc)
                    tables.check_reports({"test": "original"}, [report])
            report.write_text(body)
            with self.assertRaises(ValueError):
                tables.check_reports({"test": "original", "missing": "other"}, [report])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "binary reducer requires NumPy")
class Binary(unittest.TestCase):
    def setUp(self):
        import reduce

        self.r = reduce
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)
        self.plan = {"warm": 1, "n": 4, "per": 2, "skip": 1}
        self.pairs = [
            (1, 501),
            (601, 1001),
            (1020, 1023),
            (1030, 1032),
            (1040, 1340),
            (1350, 1351),
            (1360, 1364),
        ]

    def measure(self):
        (self.path / "pairs.bin").write_bytes(
            b"".join(struct.pack("<QQ", *p) for p in self.pairs)
        )
        return self.r.pairs(self.path, self.plan)

    def test_keep_every_warmup_out(self):
        s, b, h = self.measure()
        self.assertEqual(
            (s["n"], s["median_ns"], s["max_ns"], s["first_ns"], s["excluded"]),
            (4, 2, 4, 500, 3),
        )
        self.assertEqual([x["max_ns"] for x in b], [3, 4])
        self.assertEqual([x["ns"] for x in h], [1, 2, 3, 4])

    def test_nonserial_or_missing_stamp(self):
        for pair in [(0, 1300), (1041, 1041), (1031, 1300)]:
            self.pairs[4] = pair
            with self.assertRaises(ValueError):
                self.measure()

    def test_missing_pair(self):
        self.pairs.pop()
        with self.assertRaises(ValueError):
            self.measure()

    def test_wrong_witness_record_width(self):
        self.pairs *= 5
        with self.assertRaises(ValueError):
            self.measure()

    def test_partial_gap_log(self):
        p = self.path / "log.bin"
        p.write_bytes(bytes(88))
        with self.assertRaises(ValueError):
            self.r.endpoint(p, 10, 1)

    def test_shifted_scan_control_outside_run(self):
        import numpy as np

        plan = {"n": 1, "warm": 1, "per": 1, "order": "3", "skip": 1}
        rows = np.zeros((3, 8), dtype="<i8")
        rows[0, 2] = 1000000
        rows[-1, 5] = 200000000
        rows.tofile(self.path / "server.bin")
        scan = self.path / "scans.csv"
        with scan.open("w", newline="") as out:
            csv.writer(out).writerows(
                [
                    ["seq", "prior_before", "after"],
                    [6, 10, 20],
                    [7, 150000000, 150000010],
                ]
            )
        log = [[(149999999, 150099999, 0, 0, 0, 0)], []]
        result = self.r.overlaps(self.path, plan, log, scan)
        self.assertEqual(result, [{"before_us": 0, "during_us": 100, "after_us": ""}])


if __name__ == "__main__":
    unittest.main()
