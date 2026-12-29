"""Kiểm Run All, phục hồi trial, cách chọn model và graph lượng tử thật trên CPU."""

import copy
from contextlib import nullcontext
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch, Mock
import zipfile

import nbformat
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort

from ocr.adaptation import common, search, pc_setup, suite, vnlp_notebook as notebook
from ocr.adaptation import quantize as q
from ocr.adaptation import measurement as measure
from ocr.adaptation import data
from ocr.adaptation import notebook as commands
from ocr.adaptation import paddle as paddle_adapter


class AutomationTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"VN_LPR_OCR_CONFIG": str(notebook.PROFILE)})
        env.start()
        self.addCleanup(env.stop)
        self.base = common.settings()
        self.plan = common.read_json(search.PLAN)

    def test_trial_isolation_source_architecture_and_batch_recovery(self):
        root = common.ROOT / "runs/ocr_vnlp/tuning/testing"
        spec = {**self.plan["models"]["VietLPR_v1"], "factor": 1}
        first, path = search.trial_config(
            self.base, "VietLPR_v1", spec, root, "initial_1"
        )
        retry, path2 = search.trial_config(
            self.base, "VietLPR_v1", spec, root, "initial_1", 1
        )
        model = first["models"][0]
        retry_model = retry["models"][0]
        self.assertEqual(model["source_config"], "configs/ocr/vietlpr_v2.json")
        self.assertEqual(model["source_training"]["rec_lr"], 0.0015)
        self.assertEqual(
            retry_model["training"]["rec_batch"], model["training"]["rec_batch"] // 2
        )
        self.assertNotEqual(path, path2)
        self.assertEqual(first["dataset_fingerprint"], self.base["dataset_fingerprint"])
        self.assertEqual(first["prepared_data_dir"], retry["prepared_data_dir"])
        self.assertNotIn("trial_context", self.base)

    def test_smoke_cannot_read_test_or_promote_to_benchmark(self):
        cfg = {**self.base, "smoke_limit": 16}
        with (
            patch.object(data, "settings", return_value=cfg),
            patch.object(data, "read_split") as read,
        ):
            with self.assertRaisesRegex(ValueError, "smoke"):
                data.rows("test")
            read.assert_not_called()

    def test_paddle_model_batch_overrides_survive_trial_and_oom_retry(self):
        base = copy.deepcopy(self.base)
        model = next(m for m in base["models"] if m["name"] == "PP-OCRv4_mobile")
        model["training"] = {"det_batch": 8, "rec_batch": 32}
        spec = {**self.plan["models"]["PP-OCRv4_mobile"], "factor": .1}
        root = common.ROOT / "runs/ocr_vnlp/tuning/test-batch-overrides"
        for attempt, expected in ((0, (8, 32)), (1, (4, 16))):
            cfg, _ = search.trial_config(base, model["name"], spec, root, "initial_1", attempt)
            actual = next(m for m in cfg["models"] if m["name"] == model["name"])["training"]
            self.assertEqual((actual["det_batch"], actual["rec_batch"]), expected)

    def test_selection_uses_val_accuracy_cer_and_stable_ties(self):
        def row(acc, cer, s):
            return {"status": s, "scores": {"ACC": acc, "CER": cer}}

        first = row(94, 1, "complete")
        lower_cer = row(94, 0.7, "complete")
        self.assertIs(
            search.best_trial([row(99, 0, "failed"), first, lower_cer]), lower_cer
        )
        self.assertIs(search.best_trial([first, copy.deepcopy(first)]), first)
        with self.assertRaises(RuntimeError):
            search.best_trial([row(100, 0, "failed")])

    def test_late_improvement_extends_in_new_schedule_and_stays_bounded(self):
        model = self.plan["models"]["CCT_S_VN"]
        winner = {
            "status": "complete",
            "spec": {**model, "factor": 1},
            "curves": {"rec": [{"epoch": 100, "ACC": 98}]},
        }
        spec, reason = search.adaptive_spec(winner, [winner], model, self.plan)
        self.assertEqual(reason, "extend_budget_and_restart_schedule")
        self.assertEqual(spec["epochs"], 150)
        self.assertEqual(winner["spec"]["epochs"], 100)
        winner["spec"]["epochs"] = 200
        winner["curves"]["rec"][0]["epoch"] = 200
        next_spec, _ = search.adaptive_spec(winner, [winner], model, self.plan)
        self.assertLessEqual(next_spec["epochs"], 200)

    def test_failure_classification_does_not_swallow_unknown_errors(self):
        self.assertEqual(search.failure_kind("CUDA out of memory"), "oom")
        self.assertEqual(search.failure_kind("CCT loss/val_loss NaN/Inf"), "nonfinite")
        self.assertEqual(
            search.failure_kind("PytorchStreamReader failed reading zip archive"),
            "checkpoint_corrupt",
        )
        self.assertEqual(
            search.failure_kind("ModuleNotFoundError: wrong adapter"), "unexpected"
        )

    def test_per_task_paddle_lr_and_smoke_validation_use_source_yaml(self):
        source = common.ROOT / "third_party/PaddleOCR_training"
        if not source.is_dir():
            self.skipTest("Nguồn pin sẽ được tải trên PC")
        import yaml

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for entry in (m for m in self.base["models"] if m["family"] == "paddle"):
                for task in ("det", "rec"):
                    native = yaml.safe_load(
                        (
                            source
                            / f"configs/{task}/{entry['version']}/{entry['name']}_{task}.yml"
                        ).read_text(encoding="utf-8")
                    )
                    with (
                        patch.object(
                            paddle_adapter,
                            "directory",
                            return_value=folder / entry["name"],
                        ),
                        patch.object(
                            paddle_adapter,
                            "training_for",
                            return_value={
                                **self.base["training"],
                                "paddle_lr_scale": 0.3,
                            },
                        ),
                        patch.object(
                            paddle_adapter, "asset", return_value=folder / "pretrained"
                        ),
                        patch.object(paddle_adapter, "rows", return_value=[None] * 16),
                    ):
                        _, cfg = paddle_adapter.config_for(entry["name"], task, source)
                    self.assertAlmostEqual(
                        cfg["Optimizer"]["lr"]["learning_rate"],
                        native["Optimizer"]["lr"]["learning_rate"] * 0.3,
                    )
                    self.assertEqual(cfg["Global"]["eval_batch_epoch"], 1)
                    self.assertFalse(cfg["Global"]["use_amp"])
                    self.assertEqual(
                        cfg["Global"]["save_epoch_step"], cfg["Global"]["epoch_num"]
                    )

    def test_all_seven_searches_complete_and_second_run_skips_finished_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            states = {}

            def run_trial(base, plan, name, spec, study, number, smoke=False):
                return {
                    "status": "complete",
                    "name": name,
                    "spec": spec,
                    "folder": str(root / name / number),
                    "scores": {
                        "ACC": 95
                        if spec["factor"] == plan["models"][name]["lr_factors"][1]
                        else 90,
                        "CER": 1,
                    },
                    "curves": {
                        "rec": [
                            {"epoch": 1, "ACC": 95},
                            {"epoch": spec["epochs"], "ACC": 90},
                        ]
                    },
                }

            def promote(name, winner, key, plan, trials):
                target = root / name
                target.mkdir(exist_ok=True)
                (target / "frozen.json").write_text("{}")
                states[name] = {
                    "details": {
                        "study_id": key,
                        "convergence": {"rec": "plateau_observed"},
                    },
                    "smoke_only": False,
                }
                return states[name]

            with (
                patch.object(
                    search,
                    "study",
                    return_value=(self.base, self.plan, "study-test", root),
                ),
                patch.object(
                    search,
                    "directory",
                    side_effect=lambda name=None: root / name if name else root,
                ),
                patch.object(search, "run_trial", side_effect=run_trial) as runner,
                patch("ocr.adaptation.quality.prepare_baseline",return_value=None),
                patch("ocr.adaptation.quality.select_paddle",side_effect=lambda name,trials,*args: search.best_trial(trials)),
                patch("ocr.adaptation.quality.verify_quality"),
                patch.object(search, "promote", side_effect=promote),
                patch.object(search, "prune_native", return_value=[]),
                patch.object(
                    search, "validate_frozen", side_effect=lambda name: states[name]
                ),
                patch.object(
                    search, "model_lock", side_effect=lambda path: nullcontext()
                ),
            ):
                for m in self.base["models"]:
                    search.optimize_model(m["name"])
                self.assertEqual(runner.call_count, 7 * 4)
                self.assertEqual(len(search.finalized()["models"]), 7)
                for m in self.base["models"]:
                    search.optimize_model(m["name"])
                self.assertEqual(runner.call_count, 7 * 4)
                states["VietLPR_v1"]["smoke_only"] = True
                with self.assertRaisesRegex(ValueError, "bảy model"):
                    search.finalized()

    def test_oom_auto_restarts_separate_attempt_with_lower_batch(self):
        parent = common.ROOT / "runs/ocr_vnlp/tuning"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            root = Path(temp)
            calls = []

            def execute(command, log):
                calls.append((list(command), common.settings()))
                log.parent.mkdir(parents=True, exist_ok=True)
                if len(calls) == 1:
                    log.write_text("CUDA out of memory", encoding="utf-8")
                    raise RuntimeError("OOM")

            assessment = {
                "scores": {"ACC": 94, "CER": 1},
                "curves": {"rec": [{"epoch": 100, "ACC": 94}]},
            }
            real_read = search.read_json

            def read(path):
                return (
                    assessment
                    if Path(path).name == "assessment.json"
                    else real_read(path)
                )

            spec = {**self.plan["models"]["CCT_S_VN"], "factor": 1}
            disk_usage = Mock(return_value=Mock(free=100 * 1024**3))
            with (
                patch.object(search, "checked_run", side_effect=execute),
                patch.object(search, "python_for", return_value=Path("python.exe")),
                patch.object(search, "read_json", side_effect=read),
                patch.object(search, "digest", return_value="model-sha"),
                patch.object(search.shutil, "disk_usage", disk_usage),
            ):
                result = search.run_trial(
                    self.base, self.plan, "CCT_S_VN", spec, root, "trial_1"
                )
            disk_usage.assert_called_once_with(root)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["attempt"], 1)
            first = next(m for m in calls[0][1]["models"] if m["name"] == "CCT_S_VN")
            second = next(m for m in calls[1][1]["models"] if m["name"] == "CCT_S_VN")
            self.assertEqual(
                second["training"]["rec_batch"], first["training"]["rec_batch"] // 2
            )
            self.assertEqual(len(calls), 3)
            self.assertEqual(os.environ["VN_LPR_OCR_CONFIG"], str(notebook.PROFILE))

    def test_measurement_warms_up_outside_timer_and_keeps_reference_order(self):
        calls = []

        def infer(x):
            calls.append(x)
            return {"text": str(x)}

        with patch.object(
            measure.time,
            "perf_counter_ns",
            side_effect=[0, 1000000, 0, 2000000, 0, 3000000],
        ):
            pred, times, context = measure.measure_pass(
                infer, [0, 1, 2], "warm", {"warmup": 2}, 42, lambda: "snapshot"
            )
        self.assertEqual(calls[:2], ["warm", "warm"])
        self.assertEqual(pred, ["0", "1", "2"])
        self.assertEqual(sorted(times), [1, 2, 3])
        self.assertEqual(context, "snapshot")

    def test_child_unicode_log_survives_windows_default_code_page(self):
        with tempfile.TemporaryDirectory() as temp:
            output = io.StringIO()
            with (
                patch.object(commands, "directory", return_value=Path(temp)),
                redirect_stdout(output),
            ):
                commands.run(sys.executable, "-c", "print('Tiếng Việt: thử train')")
            self.assertIn("Tiếng Việt: thử train", output.getvalue())
            logs = list((Path(temp) / "logs").glob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("Tiếng Việt: thử train", logs[0].read_text(encoding="utf-8"))

    def test_quant_selection_rejects_fast_inaccurate_and_marks_failed_gate(self):
        plan = self.plan["quantization"]
        base = {"ACC": 95, "CER": 1}
        fast = {"Speed": 1, "scores": {"ACC": 90, "CER": 5}}
        good = {"Speed": 2, "scores": {"ACC": 95, "CER": 1.1}}
        chosen = q.choose_candidate([fast, good], base, plan)
        self.assertEqual(chosen["Speed"], 2)
        self.assertTrue(chosen["quality_gate"])
        failed = q.choose_candidate([fast], base, plan)
        self.assertFalse(failed["quality_gate"])
        self.assertEqual(failed["scores"], fast["scores"])
        with self.assertRaises(RuntimeError):
            q.choose_candidate([], base, plan)

    def test_quant_table_ranks_fps_and_uses_slowest_as_one(self):
        def row(name, acc, speed):
            return {
                "Model": name,
                "ACC": acc,
                "CER": 1,
                "Speed": speed,
                "Speed_std": 0.1,
                "FPS": 1000 / speed,
                "Size_MB": 1,
                "quality_gate": True,
            }

        table = q.render([row("slow_FP32", 98, 3), row("fast_INT8_mixed", 97, 1)])
        self.assertLess(table.index("fast_INT8"), table.index("slow_FP32"))
        self.assertIn("3.00 | 1.00 | PASS", table)
        self.assertIn("1.00 | 1.00 | PASS", table)

    def test_bootstrap_laptop_guard_precedes_all_install_and_data_actions(self):
        with (
            patch.object(pc_setup, "guard", side_effect=RuntimeError("laptop")),
            patch.object(pc_setup, "ensure_environments") as install,
            patch.object(pc_setup, "ensure_dataset") as dataset,
        ):
            with self.assertRaisesRegex(RuntimeError, "laptop"):
                notebook.bootstrap()
            install.assert_not_called()
            dataset.assert_not_called()

    def test_reference_cpu_accepts_14600k_and_14600kf_only(self):
        self.assertTrue(pc_setup.is_reference_cpu("Intel Core i5-14600K"))
        self.assertTrue(pc_setup.is_reference_cpu("Intel Core i5-14600KF"))
        self.assertFalse(pc_setup.is_reference_cpu("Intel Core i5-14600H"))

    def test_paddle_training_and_export_use_compatible_environments(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(
            suite, "ROOT", Path(temp)
        ):
            expected = {
                "paddle": Path(temp) / ".venv-train-paddle" / "Scripts/python.exe",
                "paddle_export": Path(temp)
                / ".venv-paddle-export"
                / "Scripts/python.exe",
            }
            for path in expected.values():
                path.parent.mkdir(parents=True)
                path.touch()
            for family, path in expected.items():
                with self.subTest(family=family):
                    self.assertEqual(suite.python_for(family), path)

    def test_paddle_export_action_uses_cpu_converter_environment(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(suite, "ROOT", Path(temp)),
            patch.object(
                suite,
                "directory",
                side_effect=lambda name=None: Path(temp) / (name or "runs"),
            ),
            patch.object(suite, "python_for", side_effect=lambda family: Path(f"python-{family}")),
            patch.object(suite, "checked_run") as checked_run,
            patch.object(suite, "model_lock", return_value=nullcontext()),
            patch("ocr.adaptation.data.prepare"),
            patch.object(suite, "save_json"),
            patch.object(suite, "validate_frozen"),
        ):
            suite.run(["PP-OCRv4_mobile"])

        calls = [call.args[0] for call in checked_run.call_args_list]
        self.assertEqual(calls[0][:4], [Path("python-cct"), "-m", "ocr.adaptation.preflight", "torch"])
        self.assertEqual(calls[1][:4], [Path("python-paddle"), "-m", "ocr.adaptation.preflight", "paddle"])
        self.assertEqual(calls[2][0], Path("python-paddle"))
        self.assertEqual(calls[3][0], Path("python-paddle_export"))

    def test_zip_traversal_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "vn-plate-dataset_vnlp.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("../escape.txt", "bad")
            cfg = {"dataset": "data/prepared/vn-plate-dataset_vnlp"}
            with (
                patch.object(pc_setup, "ROOT", root),
                patch.object(pc_setup, "digest", return_value=pc_setup.ZIP_SHA),
            ):
                with self.assertRaisesRegex(ValueError, "ZIP vượt"):
                    pc_setup.ensure_dataset(cfg)
            self.assertFalse((root / "escape.txt").exists())

    def prepare_notebook_root(self, root):
        (root / "paper").mkdir()
        (root / "paper/provenance.json").touch()
        policy = Path("configs/ocr/paper_release.json")
        (root / policy.parent).mkdir(parents=True)
        (root / policy).write_bytes((common.ROOT / policy).read_bytes())

    def run_training_notebook(self, root):
        book = nbformat.read(common.ROOT / "notebooks/09_train_vnlp_models.ipynb", 4)
        scope = {}
        with patch("pathlib.Path.cwd", return_value=root), patch("IPython.display.display"):
            for cell in book.cells:
                if cell.cell_type == "code":
                    exec(compile(cell.source, "09_train_vnlp_models.ipynb", "exec"), scope)

    def test_training_notebook_uses_disclosed_budget_without_a_base_benchmark(self):
        from scripts import vnlp_budgeted_search as budget

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.prepare_notebook_root(root)
            for name in ("VietLPR_v1", "CCT_S_VN"):
                path = root / "runs/ocr_vnlp" / name / "frozen.json"
                path.parent.mkdir(parents=True)
                path.touch()
            with (
                patch.object(pc_setup, "guard") as guard,
                patch("scripts.training_memory_preflight.check"),
                patch("scripts.training_memory_preflight.configure_training_cpu"),
                patch.object(budget, "train_model") as train,
                patch("ocr.adaptation.vnlp_notebook") as flow,
            ):
                flow.selection_table.return_value = "validation"
                self.run_training_notebook(root)
                guard.assert_called_once_with(gpu=True)
                flow.bootstrap.assert_called_once_with(training=True)
                flow.prepare.assert_called_once_with()
                self.assertEqual([c.args[0] for c in train.call_args_list], list(budget.load_policy()["models"]))
                flow.finalize.assert_called_once_with()

    def test_existing_benchmark_resumes_release_without_training(self):
        from scripts.paper_release import runner

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.prepare_notebook_root(root)
            base = root / runner.config()["base_benchmark"]
            base.mkdir(parents=True)
            (base / "manifest.json").touch()
            with (
                patch.object(pc_setup, "guard") as guard,
                patch.object(runner, "notebook_run") as resume,
                patch.object(runner, "comparison", return_value="FP32"),
                patch.object(notebook, "bootstrap") as bootstrap,
            ):
                self.run_training_notebook(root)
                guard.assert_called_once_with(gpu=False)
                resume.assert_called_once_with(resume=True)
                bootstrap.assert_not_called()


class ActualQuantizationTests(unittest.TestCase):
    def graph(self, path):
        rng = np.random.default_rng(7)
        weights = rng.normal(size=(32, 32)).astype(np.float32) * 0.1
        graph = helper.make_graph(
            [helper.make_node("MatMul", ["input", "weight"], ["output"])],
            "toy",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 32])],
            [numpy_helper.from_array(weights, "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.save(model, path)
        return rng.normal(size=(1, 32)).astype(np.float32)

    def test_actual_dynamic_int8_and_int4_graphs_execute_on_cpu(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fp32.onnx"
            x = self.graph(source)
            q.make_int8(source, root / "int8.onnx", [], {"method": "dynamic"})
            q.make_int4(source, root / "int4.onnx", 32)
            for name, op in (("int8", "MatMulInteger"), ("int4", "MatMulNBits")):
                graph = q.graph_info(root / f"{name}.onnx")
                self.assertGreater(graph["ops"].get(op, 0), 0)
                engine = ort.InferenceSession(
                    str(root / f"{name}.onnx"), providers=["CPUExecutionProvider"]
                )
                y = engine.run(None, {"input": x})[0]
                self.assertEqual(y.shape, (1, 32))
                self.assertTrue(np.isfinite(y).all())

    def test_actual_static_int8_conv_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "conv.onnx"
            weights = np.ones((1, 1, 3, 3), np.float32) * 0.1
            graph = helper.make_graph(
                [
                    helper.make_node(
                        "Conv", ["input", "weight"], ["output"], kernel_shape=[3, 3]
                    )
                ],
                "conv",
                [
                    helper.make_tensor_value_info(
                        "input", TensorProto.FLOAT, [1, 1, 8, 8]
                    )
                ],
                [
                    helper.make_tensor_value_info(
                        "output", TensorProto.FLOAT, [1, 1, 6, 6]
                    )
                ],
                [numpy_helper.from_array(weights, "weight")],
            )
            model = helper.make_model(
                graph, opset_imports=[helper.make_opsetid("", 17)]
            )
            model.ir_version = 9
            onnx.save(model, source)
            samples = [
                np.random.default_rng(i).random((1, 1, 8, 8), dtype=np.float32)
                for i in range(3)
            ]
            for activation, weight in (("s8", "s8"), ("u8", "s8"), ("u8", "u8")):
                out = root / f"{activation}{weight}.onnx"
                q.make_int8(
                    source,
                    out,
                    samples,
                    {
                        "method": "minmax",
                        "activation": activation,
                        "weight": weight,
                        "ops": ["Conv", "Relu"],
                    },
                )
                self.assertTrue(q.graph_info(out)["quantized"])
                actual = ort.InferenceSession(
                    str(out), providers=["CPUExecutionProvider"]
                ).run(None, {"input": samples[0]})[0]
                self.assertTrue(np.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()
