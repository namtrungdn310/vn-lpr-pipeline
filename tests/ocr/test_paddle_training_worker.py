"""Resource checks and resume metadata used by the native training wrapper."""

from pathlib import Path
import pickle
import tempfile
import unittest

from scripts.paddle_training_worker import restore_step, unsafe_memory


class TrainingWorkerTests(unittest.TestCase):
    def test_resume_preserves_rec_best_accuracy_instead_of_resetting_it(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint=Path(temp)/"latest"
            checkpoint.with_suffix(".states").write_bytes(pickle.dumps({"epoch":40,"global_step":12000,
                "best_model_dict":{"acc":.98,"best_epoch":34,"start_epoch":3,"global_step":600}}))
            actual=restore_step({"acc":0.0,"start_epoch":41},checkpoint)
            self.assertEqual(actual,{"acc":.98,"best_epoch":34,"start_epoch":41,"global_step":12000})

    def test_resume_restores_step_without_replacing_best_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "latest"
            checkpoint.with_suffix(".states").write_bytes(pickle.dumps({"epoch": 8, "global_step": 9208}))
            metadata = {"start_epoch": 9, "hmean": .55, "best_epoch": 5}
            actual = restore_step(metadata, checkpoint)
            self.assertEqual(actual, {"start_epoch": 9, "hmean": .55, "best_epoch": 5, "global_step": 9208})

    def test_high_commit_is_unsafe_even_with_free_physical_ram(self):
        self.assertTrue(unsafe_memory({"available_gib": 15, "commit_fraction": .94}))
        self.assertFalse(unsafe_memory({"available_gib": 12, "commit_fraction": .70}))
        self.assertTrue(unsafe_memory({"available_gib": 3, "commit_fraction": .60}))
