import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.create_smoke_dataset import create_smoke_dataset


class SmokeDatasetTests(unittest.TestCase):
    def test_reservoir_sample_is_exact_and_deterministic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.csv"
            first = root / "first.csv"
            second = root / "second.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Flow ID", "Label"])
                for index in range(10):
                    writer.writerow([f"b-{index}", "Benign"])
                for index in range(8):
                    writer.writerow([f"a-{index}", "Attack"])

            self.assertEqual(
                create_smoke_dataset(
                    source,
                    first,
                    benign_rows=4,
                    anomaly_rows=3,
                    seed=7,
                ),
                (4, 3),
            )
            create_smoke_dataset(
                source,
                second,
                benign_rows=4,
                anomaly_rows=3,
                seed=7,
            )
            self.assertEqual(first.read_bytes(), second.read_bytes())

            with first.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            counts = Counter(row["Label"] for row in rows)
            self.assertEqual(counts, {"Benign": 4, "Attack": 3})


if __name__ == "__main__":
    unittest.main()
