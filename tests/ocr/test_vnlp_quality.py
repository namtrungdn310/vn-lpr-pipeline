import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from ocr.adaptation.quality_preprocessing import unwrap_rows,lprnet_input
from ocr.adaptation.paddle import native_eval_resize
from ocr.adaptation.quality import score_key,verify_quality
from ocr.adaptation.search import prune_native


class QualityTests(unittest.TestCase):
    def test_two_rows_are_unwrapped_without_labels(self):
        pixels=np.full((80,100,3),255,np.uint8)
        for y in (10,50):
            for x in (10,30,50,70):cv2.rectangle(pixels,(x,y),(x+8,y+18),(0,0,0),-1)
        output=unwrap_rows(pixels)
        self.assertGreater(output.shape[1],pixels.shape[1])
        self.assertLess(output.shape[0],pixels.shape[0])
        data=lprnet_input(pixels,{"preprocessing":"image_only_rows_v1"})
        self.assertEqual(data.shape,(1,3,24,94))
        self.assertTrue(np.isfinite(data).all())

    def test_wide_single_line_and_blank_are_retained(self):
        for shape in ((30,150,3),(80,100,3)):
            p=np.full(shape,255,np.uint8)
            self.assertIs(unwrap_rows(p),p)

    def test_native_eval_default_and_explicit_resize_are_respected(self):
        def cfg(op):return {"Eval":{"dataset":{"transforms":[{"DetResizeForTest":op}]}}}
        self.assertEqual(native_eval_resize(cfg(None))["limit_side_len"],736)
        self.assertEqual(native_eval_resize(cfg(None))["limit_type"],"min")
        self.assertEqual(native_eval_resize(cfg({"limit_side_len":640,"limit_type":"max"}))["limit_type"],"max")

    def test_score_selection_prioritizes_accuracy_then_lower_cer(self):
        self.assertGreater(score_key({"ACC":99,"CER":1}),score_key({"ACC":98,"CER":.1}))
        self.assertGreater(score_key({"ACC":99,"CER":.1}),score_key({"ACC":99,"CER":1}))

    def test_benchmark_gate_rejects_missing_quality_evidence(self):
        with patch('ocr.adaptation.quality.settings',return_value={"quality_policy":"policy.json"}):
            with self.assertRaises(ValueError):verify_quality({"LPRNet_VN":{"details":{}}})
            verify_quality({"LPRNet_VN":{"details":{"quality_checks":{"status":"passed"}}}})

    def test_native_component_donors_are_not_pruned(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            donor=root/'donor';loser=root/'loser'
            for folder in (donor,loser):folder.mkdir();(folder/'best.pth').write_bytes(b'checkpoint')
            trials=[{"status":"complete","folder":str(p)} for p in (donor,loser)]
            winner={"folder":str(root/'paired'),"component_source_folders":[str(donor)]}
            prune_native(trials,winner,root)
            self.assertTrue((donor/'best.pth').is_file())
            self.assertFalse((loser/'best.pth').exists())
