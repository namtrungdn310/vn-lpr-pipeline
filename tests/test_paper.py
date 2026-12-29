"""Check the published tables offline, with the Python standard library only."""

import csv
import json
from pathlib import Path
import statistics
import unittest


PAPER = Path(__file__).resolve().parents[1] / "paper"


def read_csv(name):
    with (PAPER / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads((PAPER / "metrics.json").read_text(encoding="utf-8"))
        cls.ocr = data["ocr"]
        cls.yolo = data["yolo"]
        cls.quantized = data["quantized"]
        cls.fp32 = next(r for r in cls.ocr if r["Model"] == "VietLPR_v1")

    def test_counts_and_rates(self):
        self.assertEqual(len({r["Model"] for r in self.ocr}), 7)
        self.assertEqual({r["kind"] for r in self.yolo}, {"fp32", "int8", "int4"})
        self.assertEqual({r["variant"] for r in self.quantized},
                         {"int8_matmul", "int8_conv_matmul", "int4_weight_only"})
        for r in self.ocr + self.quantized:
            self.assertEqual((r["samples"], r["reference_characters"]), (1886, 15027))
            self.assertAlmostEqual(r["ACC"], 100 * r["correct"] / r["samples"])
            self.assertAlmostEqual(r["CER"], 100 * r["character_errors"] / r["reference_characters"])
        for r in self.yolo:
            self.assertEqual((r["images"], r["objects"]), (258, 288))
            self.assertEqual(r["TP"] + r["FN"], r["objects"])
            self.assertAlmostEqual(r["Precision"], 100 * r["TP"] / (r["TP"] + r["FP"]))
            self.assertAlmostEqual(r["Recall"], 100 * r["TP"] / r["objects"])

    def test_five_pass_latency_and_ranking(self):
        self.assertEqual(self.ocr, sorted(self.ocr, key=lambda r: (-r["ACC"], r["CER"], r["Speed"])))
        for r in self.ocr + self.quantized + self.yolo:
            self.assertEqual(len(r["round_mean_ms"]), 5)
            self.assertAlmostEqual(r["Speed"], statistics.mean(r["round_mean_ms"]))
            self.assertAlmostEqual(r["Speed_std"], statistics.stdev(r["round_mean_ms"]))
            self.assertAlmostEqual(r["FPS"], 1000 / r["Speed"])
        for rows in (self.ocr, self.yolo):
            slowest = max(r["Speed"] for r in rows)
            for rank, r in enumerate(rows, 1):
                self.assertEqual(r["Rank"], rank)
                self.assertAlmostEqual(r["Speedup"], slowest / r["Speed"])

    def test_exports_match_measurements(self):
        aliases = {"ACC_percent": "ACC", "CER_percent": "CER", "Speed_ms": "Speed",
                   "Speed_SD_ms": "Speed_std"}
        for name, rows in (("ocr", self.ocr), ("yolo", self.yolo),
                           ("vietlpr", [dict(self.fp32, variant="FP32")] + self.quantized)):
            md = (PAPER / f"{name}.md").read_text(encoding="utf-8").splitlines()
            tex = (PAPER / f"{name}.tex").read_text(encoding="utf-8").splitlines()
            for record, row in zip(read_csv(name), rows, strict=True):
                label = record.get("Model") or record["variant"]
                with self.subTest(table=name, model=label):
                    for key, value in record.items():
                        self.assertEqual(value, str(row[aliases.get(key, key)]))
                    metrics = ("AP50", "AP50_95", "Precision", "Recall") if name == "yolo" else ("ACC", "CER")
                    numbers = [f"{row[k]:.4f}" for k in metrics]
                    numbers.extend([f"{row['Speed']:.3f}", f"{row['Speed_std']:.3f}", f"{row['FPS']:.2f}"])
                    if name != "vietlpr":
                        numbers.append(f"{row['Speedup']:.2f}")
                    if name == "yolo":
                        numbers.append(f"{row['Size_MB']:.3f}")
                    lines = [next(line for line in md if f"| {label} |" in line),
                             next(line for line in tex if row.get("kind", label).replace("_", r"\_") in line)]
                    for line in lines:
                        for number in numbers:
                            self.assertIn(number, line)
