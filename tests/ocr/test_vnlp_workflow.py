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
        self.assertEqual(Path(cfg["run_dir"]), common.directory("VietLPR_v1"))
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

    def test_notebooks_run_all_with_hardware_guard_and_without_manual_flags(self):
        paths = [
            "09_train_vnlp_models.ipynb",
            "10_evaluate_vnlp_models.ipynb",
            "11_quantize_vnlp_vietlpr.ipynb",
        ]
        for name in paths:
            with self.subTest(name=name):
                nb = nbformat.read(common.ROOT / "notebooks" / name, 4)
                nbformat.validate(nb)
                assignments = {}
                sources = []
                for cell in nb.cells:
                    if cell.cell_type != "code":
                        continue
                    sources.append(cell.source)
                    tree = ast.parse(cell.source)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Assign) and isinstance(
                            node.value, ast.Constant
                        ):
                            for target in node.targets:
                                if isinstance(target, ast.Name):
                                    assignments[target.id] = node.value.value
                self.assertFalse(any(k.startswith("RUN_") for k in assignments))
                self.assertIn("workflow.bootstrap(training=", sources[0])
                self.assertTrue(
                    all(
                        not cell.outputs
                        for cell in nb.cells
                        if cell.cell_type == "code"
                    )
                )
                joined = "\n".join(sources)
                if name.startswith("09"):
                    for model in common.settings()["models"]:
                        self.assertIn(
                            'workflow.train_model("' + model["name"] + '")', joined
                        )
                    self.assertIn("workflow.finalize()", joined)
                elif name.startswith("10"):
                    self.assertIn("workflow.benchmark(resume=True)", joined)
                else:
                    self.assertIn("workflow.quantize()", joined)

    def test_no_completed_results_cannot_show_old_comparison(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(vnlp_notebook, "directory", return_value=Path(temp)),
        ):
            self.assertIn("Chưa có benchmark VNLP", vnlp_notebook.comparison())


if __name__ == "__main__":
    unittest.main()
