"""Regression tests using fabricated records only."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from scripts.split_datasets import FIELDS, partition, verify_study_counts


def row(index, source_site, source_label, label=None, site=None):
    return dict(source_site=source_site, source_label=source_label, site=site or source_site,
                label=label or source_label, path=f"SPECT/mock_{index:05d}.raw",
                zscore_path=f"zscore/mock_{index:05d}.raw")


def fixture():
    return [
        *(row(i, "A", "AD") for i in range(1, 7)),
        *(row(i, "A", "DLB") for i in range(7, 13)),
        row(13, "A-annex", "DLB", site="A"),
        row(14, "A", "dementia", label="AD"),
        row(15, "B", "MCI"),
        row(16, "H", "AD"),
    ]


class SplitTests(unittest.TestCase):
    def test_pool_matches_legacy_union_and_ignores_input_order(self):
        rows = fixture()
        before, pool, excluded = partition(rows, "A", "H", per_class=4)
        rng = np.random.default_rng(20261203)
        legacy_union = set()
        for label in ("AD", "DLB"):
            keys = sorted(r["path"] for r in rows
                          if r["source_site"] == "A" and r["source_label"] == label)
            order = rng.permutation(len(keys))
            legacy_union.update(keys[i] for i in order[:2])
            legacy_union.update(keys[i] for i in order[2:4])
        self.assertEqual({r["path"] for r in pool}, legacy_union)
        self.assertEqual({r["path"] for r in partition(rows[::-1], "A", "H", per_class=4)[1]},
                         legacy_union)
        self.assertTrue({13, 14, 15}.issubset(
            {int(Path(r["path"]).stem.split("_")[1]) for r in before}))
        self.assertEqual([r["source_site"] for r in excluded], ["H"])
        self.assertFalse(legacy_union & {r["path"] for r in before})

    def test_duplicate_paths_and_invalid_sites_are_rejected(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "unique"):
            partition(rows + [rows[0]], "A", "H", per_class=4)
        with self.assertRaisesRegex(ValueError, "absent"):
            partition(rows, "A", "not-present", per_class=4)

    def test_study_counts_distinguish_fixture_from_real_run(self):
        rows = fixture()
        with self.assertRaisesRegex(ValueError, "study counts"):
            verify_study_counts(rows, *partition(rows, "A", "H", per_class=4), "A")

    def test_cli_writes_only_workflow_columns_and_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "synthetic.csv"
            with path.open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=(*FIELDS, "private_extra"))
                writer.writeheader()
                writer.writerows(dict(row, private_extra="SYNTHETIC_DO_NOT_COPY")
                                 for row in fixture())
            command = [sys.executable, "scripts/split_datasets.py", "--input", str(path),
                       "--output-dir", str(root / "out"), "--downstream-site", "A",
                       "--excluded-site", "H", "--per-class", "4"]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual({p.name for p in (root / "out").iterdir()},
                             {"cl_train.csv", "downstream_pool.csv", "split_counts.json"})
            pool = (root / "out" / "downstream_pool.csv").read_text(encoding="utf-8-sig")
            self.assertNotIn("SYNTHETIC_DO_NOT_COPY", pool)
            self.assertEqual(tuple(pool.splitlines()[0].split(",")), FIELDS)
            self.assertEqual(len(pool.splitlines()), 9)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
