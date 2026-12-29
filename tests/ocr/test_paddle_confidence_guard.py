import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.paddle_guarded_runtime import guard_result,pipeline_from_directory


class ConfidenceGuardTests(unittest.TestCase):
    def test_uncertain_row_rescue_keeps_native_prediction_without_mutating_trace(self):
        result={'text':'36C29COC20483','native_text':'36C20483','confidence':.75,
            'source':'image_rows','lines':['36C29COC','20483'],'boxes':[[1,2,3]]}
        before=copy.deepcopy(result);guarded=guard_result(result,.85)
        self.assertEqual(guarded['text'],'36C20483')
        self.assertEqual(guarded['alternative_text'],result['text'])
        self.assertEqual(guarded['alternative_confidence'],.75)
        self.assertNotIn('confidence',guarded)
        self.assertEqual(result,before)

    def test_confident_rescue_and_native_detection_are_retained(self):
        for source,score in [('image_rows',.85),('image_rows',.99),('det',.6),('image_full',.6)]:
            output={'source':source,'confidence':score,'text':'36C22170','native_text':''}
            self.assertIs(guard_result(output,.85),output)

    def test_bad_runtime_version_fails_before_model_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);(base/'onnx').mkdir()
            (base/'onnx/runtime.json').write_text(json.dumps({'family':'paddle_guarded',
                'confidence_guard':{'source_sha256':'changed','policy_sha256':'changed'}}))
            with self.assertRaisesRegex(ValueError,'guard code/policy changed'):
                pipeline_from_directory(base)


if __name__=='__main__':unittest.main()
