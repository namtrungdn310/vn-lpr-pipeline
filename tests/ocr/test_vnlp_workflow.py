"""Kiểm profile/notebook mới không lẫn dataset hoặc kiến trúc lịch sử."""

import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat

from ocr.adaptation import common, data, vnlp_notebook, vietlpr


class VnlpWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ, {"VN_LPR_OCR_CONFIG": str(vnlp_notebook.PROFILE)}
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_all_seven_retrain_and_use_separate_paths(self):
        cfg = common.settings()
        self.assertEqual(len(cfg["models"]), 7)
        self.assertTrue(all(m["train"] for m in cfg["models"]))
        self.assertEqual(cfg["run_dir"], "runs/ocr_vnlp")
        self.assertEqual(cfg["dataset"], "data/prepared/vn-plate-dataset_vnlp")
        self.assertEqual(cfg["precision"], "FP32")
        self.assertEqual(cfg["benchmark"]["rounds"], 5)
        self.assertEqual(cfg["benchmark"]["threads"], 4)

    def test_public_v1_uses_original_v2_architecture_and_new_data(self):
        cfg = vietlpr.native_config()
        source = json.loads(
            (common.ROOT / "configs/ocr/vietlpr_v2.json").read_text(encoding="utf-8")
        )
        self.assertEqual(cfg["name"], "vietlpr_v2")
        self.assertEqual(cfg["model"], source["model"])
        self.assertEqual(cfg["source_reference"], source["source_reference"])
        self.assertEqual(
            Path(cfg["run_dir"]).resolve(),
            common.directory("VietLPR_v1").resolve(),
        )
        self.assertIn("vn-plate-dataset_vnlp", cfg["dataset"])

    def test_legacy_profile_still_freezes_vietlpr(self):
        with patch.dict(os.environ, {"VN_LPR_OCR_CONFIG": str(common.CONFIG)}):
            self.assertFalse(common.entry("VietLPR_v1")["train"])
            with self.assertRaisesRegex(ValueError, "Chỉ profile"):
                vietlpr.native_config()

    def test_changed_dataset_manifest_cannot_start_training(self):
        with patch.object(
            data, "read_json", return_value={"content_fingerprint": "wrong"}
        ):
            with self.assertRaisesRegex(ValueError, "Baseline"):
                data.verify_dataset()

    def test_old_vn_lprnet_weights_are_not_selected(self):
        self.assertEqual(common.entry("LPRNet_VN")["initialization"], "random")

    def test_new_notebook_does_not_change_legacy_notebook_profile(self):
        with patch.dict(os.environ, {"VN_LPR_OCR_CONFIG": str(common.CONFIG)}):
            cfg = vnlp_notebook.select_profile()
            self.assertEqual(cfg["profile"], "vnlp_seven_fp32_v1")
            self.assertEqual(os.environ["VN_LPR_OCR_CONFIG"], str(common.CONFIG))
            self.assertFalse(common.entry("VietLPR_v1")["train"])

    def test_notebooks_are_valid_python_and_pc_jobs_are_guarded(self):
        for path in (common.ROOT / "notebooks").glob("*.ipynb"):
            with self.subTest(name=path.name):
                nb = nbformat.read(path, 4)
                nbformat.validate(nb)
                cells = [c.source for c in nb.cells if c.cell_type == "code"]
                for source in cells:
                    ast.parse(source)
                if path.name.startswith(("09_", "13_", "14_")):
                    with patch("ocr.adaptation.pc_setup.guard", side_effect=RuntimeError("PC only")):
                        with self.assertRaisesRegex(RuntimeError, "PC only"):
                            exec(cells[0], {})

    def test_paper_notebooks_only_read_portable_results(self):
        for number, report in (("07", "yolo"), ("10", "ocr"), ("11", "vietlpr"), ("15", "yolo_validation")):
            with self.subTest(number=number):
                path = next((common.ROOT / "notebooks").glob(number + "_*.ipynb"))
                cells = [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]
                expected = (common.ROOT / "paper" / (report + ".md")).read_text(encoding="utf-8")
                self.assertEqual(cells[0].outputs[0].data["text/markdown"], expected)
                for directory in (common.ROOT, path.parent):
                    with (
                        patch("pathlib.Path.cwd", return_value=directory),
                        patch("subprocess.Popen", side_effect=AssertionError("Background job")),
                        patch("IPython.display.display") as display,
                    ):
                        scope = {}
                        for cell in cells:
                            exec(cell.source, scope)
                        display.assert_called_once()
                        self.assertEqual(display.call_args.args[0].data, expected)

    def test_no_completed_results_cannot_show_old_comparison(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(vnlp_notebook, "directory", return_value=Path(temp)),
        ):
            self.assertIn("Chưa có benchmark VNLP", vnlp_notebook.comparison())


if __name__ == "__main__":
    unittest.main()
