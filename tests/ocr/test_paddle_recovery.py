import copy
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ocr.adaptation.paddle_recovery import carry_checkpoint,checkpoint_epoch,inherit_retry
from ocr.adaptation.search import failure_kind
from ocr.adaptation import paddle as adapter
from ocr.adaptation.notebook import ProgressOutput


def checkpoint(folder,epoch,steps=2302):
    folder.mkdir(parents=True,exist_ok=True)
    for prefix in ("latest","best_accuracy"):
        (folder/f"{prefix}.pdparams").write_bytes(b"native weights")
        (folder/f"{prefix}.pdopt").write_bytes(pickle.dumps({
            "adam_moment":np.arange(6,dtype=np.float32),
            "LR_Scheduler":{"last_epoch":epoch*steps,"last_lr":.00009649,
                            "LinearWarmup_LR":{"last_epoch":epoch*steps-4606,"last_lr":.00009649}}}))
        (folder/f"{prefix}.states").write_bytes(pickle.dumps({"epoch":epoch,"global_step":epoch*steps}))


class RecoveryTests(unittest.TestCase):
    def test_notebook_repeated_progress_is_throttled_but_errors_are_visible(self):
        progress=ProgressOutput()
        with patch('ocr.adaptation.notebook.time.monotonic',return_value=100):
            self.assertTrue(progress.visible('eval model:: 10%|## | 200/1979 [00:10, 20it/s]'))
            self.assertFalse(progress.visible('eval model:: 11%|## | 220/1979 [00:11, 20it/s]'))
            self.assertTrue(progress.visible('ppocr INFO: epoch: [15/100], global_step: 1234'))
            self.assertFalse(progress.visible('ppocr INFO: epoch: [15/100], global_step: 1254'))
            self.assertTrue(progress.visible('RuntimeError: host memory guard'))
            self.assertTrue(progress.visible('ppocr INFO: epoch: [16/100], global_step: 1300'))

    def test_batch_retry_preserves_weights_moments_epoch_and_lr_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/"before";dst=Path(temp)/"after";checkpoint(src,14)
            report=carry_checkpoint(src,dst,4,8,9211)
            self.assertEqual(checkpoint_epoch(dst),14)
            self.assertEqual(report["next_epoch"],15)
            self.assertEqual((dst/"latest.pdparams").read_bytes(),(src/"latest.pdparams").read_bytes())
            old=pickle.loads((src/"latest.pdopt").read_bytes());new=pickle.loads((dst/"latest.pdopt").read_bytes())
            np.testing.assert_array_equal(old["adam_moment"],new["adam_moment"])
            self.assertEqual(old["LR_Scheduler"]["last_lr"],new["LR_Scheduler"]["last_lr"])
            self.assertEqual(new["LR_Scheduler"]["last_epoch"],round(14*2302*1152/2303))
            self.assertEqual(pickle.loads((dst/"latest.states").read_bytes())["global_step"],14*1151)

    def test_same_batch_retry_copies_optimizer_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as temp:
            src=Path(temp)/"before";dst=Path(temp)/"after";checkpoint(src,14)
            carry_checkpoint(src,dst,4,4,9211)
            self.assertEqual((src/"latest.pdopt").read_bytes(),(dst/"latest.pdopt").read_bytes())

    def test_incomplete_triplet_is_never_resumed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);checkpoint(folder,14);(folder/"latest.pdopt").unlink()
            self.assertEqual(checkpoint_epoch(folder),0)

    def test_host_guard_is_distinct_from_cuda_oom(self):
        self.assertEqual(failure_kind("out of memory: proactive host memory guard"),"host_memory")
        self.assertEqual(failure_kind("CUDA out of memory"),"oom")

    def test_parent_continues_same_checkpoint_after_epoch_recycling(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/"det";checkpoint(run,14)
            rec=root/"rec";checkpoint(rec,16)
            native={"Global":{"epoch_num":16},"Optimizer":{"lr":{"learning_rate":.001}}}
            config=root/"native.yml";config.write_text("same native recipe")
            commands=[]
            def execute(command,*args,**kwargs):
                commands.append(command)
                before=checkpoint_epoch(run);checkpoint(run,before+1)
                return 88 if before==14 else 0
            with patch.object(adapter,"checkout",return_value=root),patch.object(adapter,"directory",return_value=root),patch.object(adapter,"config_for",return_value=(config,native)),patch.object(adapter,"execute",side_effect=execute):
                adapter.train("PP-OCRv4_mobile")
            self.assertEqual(checkpoint_epoch(run),16)
            self.assertEqual(len(commands),2)
            for command in commands:self.assertIn(f"Global.checkpoints={run/'latest'}",command)
            self.assertTrue((run/"completed.json").is_file())
