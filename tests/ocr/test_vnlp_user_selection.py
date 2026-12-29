import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import vnlp_user_selection as selection


class UserSelectionTests(unittest.TestCase):
    def test_pin_is_scoped_to_its_dataset_and_validation_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);config=root/'pins.json';profile=root/'profile.json'
            pin={"dataset_fingerprint":"dataset-a","selection_split":"val","test_used":False,"precision":"FP32"}
            config.write_text(json.dumps({"pins":{"VietLPR_v1":pin}}))
            profile.write_text(json.dumps({"dataset_fingerprint":"dataset-a"}))
            with patch.object(selection,'PIN_CONFIG',config),patch.object(selection,'PROFILE',profile):
                self.assertEqual(selection.load_pin('VietLPR_v1'),pin)
                profile.write_text(json.dumps({"dataset_fingerprint":"dataset-b"}))
                self.assertIsNone(selection.load_pin('VietLPR_v1'))
                profile.write_text(json.dumps({"dataset_fingerprint":"dataset-a"}))
                pin['test_used']=True;config.write_text(json.dumps({"pins":{"VietLPR_v1":pin}}))
                with self.assertRaises(ValueError):selection.load_pin('VietLPR_v1')

    def test_pinned_artifact_change_is_rejected_before_any_training(self):
        pin={"scores":{"ACC":99,"CER":.298},"artifacts":{"det":{"sha256":"expected"}}}
        state={"details":{"study_id":"study","val_scores":pin['scores'],"user_selection":{"pin_sha256":"pin"}},"files":{"onnx/det.onnx":"changed"}}
        with patch.object(selection,'load_pin',return_value=pin),patch('ocr.adaptation.common.validate_frozen',return_value=state),patch('ocr.adaptation.common.digest',return_value='pin'),patch('ocr.adaptation.search.study',return_value=(None,None,'study',None)):
            with self.assertRaisesRegex(ValueError,'artifact'):selection.reuse_user_pin()
