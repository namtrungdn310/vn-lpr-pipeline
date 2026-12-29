import copy
import unittest
from unittest.mock import patch
import numpy as np

from scripts.paddle_refined_runtime import refine_result,RefinedPipeline

RULE={'minimum_native_line_characters':3,'native_complete_min_characters':7,'minimum_row_confidence':.85}


class RowRefinementTests(unittest.TestCase):
    def test_tiny_det_fragments_are_removed_without_mutating_the_source(self):
        original={'source':'det','text':'36C19490142','native_text':'36C19490142','confidence':.9}
        before=copy.deepcopy(original);out=refine_result(original,['36C','19490','1','42'],.9,RULE)
        self.assertEqual(out['text'],'36C19490');self.assertEqual(out['suppressed_native_lines'],['1','42']);self.assertEqual(original,before)

    def test_confident_complete_native_result_is_retained(self):
        original={'source':'image_rows','text':'36A425862000','native_text':'36A42586','confidence':.92}
        self.assertEqual(refine_result(original,['36A42586'],.99,RULE)['text'],'36A42586')

    def test_confident_partial_native_line_does_not_override_a_complete_rescue(self):
        original={'source':'image_rows','text':'36C22170','native_text':'36C','confidence':.95}
        self.assertEqual(refine_result(original,['36C'],.999,RULE)['text'],'36C22170')

    def test_inconsistent_native_trace_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'trace disagrees'):
            refine_result({'source':'det','native_text':'36C22170'},['wrong'],.9,RULE)

    def test_runtime_uses_only_native_crops_in_native_confidence(self):
        pipeline=object.__new__(RefinedPipeline);pipeline.rule=RULE;pipeline.drop_score=.5
        original={'source':'image_rows','text':'garbled','native_text':'36C194901','confidence':.7}
        def underlying(instance,pixels,raw):
            instance.native_crop_count=2;instance.records=[('36C19490',.99),('1',.8),('gar',.7),('bled',.7)]
            return original
        with patch('scripts.reviewed_paddle_runtime.ReviewedPaddlePipeline.recognize',underlying):
            output=pipeline.recognize(np.zeros((8,8,3),np.uint8),None)
        self.assertEqual(output['text'],'36C19490');self.assertEqual(pipeline.native_lines,['36C19490','1'])
        self.assertAlmostEqual(pipeline.native_confidence,.895)


if __name__=='__main__':unittest.main()
