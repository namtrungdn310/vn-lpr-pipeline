import unittest
from unittest.mock import patch,Mock
from types import SimpleNamespace

import numpy as np

from scripts.plate_row_layout import propose_rows
from scripts.review_paddle_inference import choose
from scripts.reviewed_paddle_runtime import ReviewedPaddlePipeline


class InferenceReviewTests(unittest.TestCase):
    def test_replacement_controller_adopts_only_matching_model_process(self):
        from scripts.vnlp_reduced_workflow import wait_for_existing_model
        matching=Mock(pid=999999,info={'cmdline':['python.exe','shim.py','scripts.vnlp_budgeted_search','--model','PP-OCRv6_small']})
        matching.is_running.side_effect=[True,False]
        other=Mock(pid=999998,info={'cmdline':['python.exe','shim.py','scripts.vnlp_budgeted_search','--model','PP-OCRv5_mobile']})
        with patch('psutil.process_iter',return_value=[matching,other]),patch('scripts.vnlp_reduced_workflow.state') as state:
            wait_for_existing_model('PP-OCRv6_small')
        matching.wait.assert_called_once_with(timeout=10)
        other.wait.assert_not_called();state.assert_called_once()

    def test_near_tie_prefers_cer_but_cannot_hide_multiple_missing_plates(self):
        rows=[{'order':0,'scores':{'correct':100,'ACC':100.,'CER':1.}},
              {'order':1,'scores':{'correct':99,'ACC':99.,'CER':.8}},
              {'order':2,'scores':{'correct':98,'ACC':98.,'CER':.1}}]
        self.assertEqual(choose(rows,100)['order'],1)

    def test_blank_and_wide_images_do_not_invent_two_rows(self):
        for shape in [(40,100,3),(10,30,3),(40,200,3)]:
            pixels=np.full(shape,255,np.uint8)
            strips=propose_rows(pixels)
            self.assertEqual(len(strips),1)
            np.testing.assert_array_equal(strips[0],pixels)

    def pipeline(self,layout):
        result=object.__new__(ReviewedPaddlePipeline)
        result.postprocess={};result.drop_score=.5;result.layout_rescue=layout
        result.sort=lambda boxes:boxes
        result.cropper=SimpleNamespace(get_minarea_rect_crop=lambda pixels,box:pixels)
        return result

    def test_missing_detection_can_be_rescued_without_gt_input(self):
        pipeline=self.pipeline(True);pixels=np.zeros((50,70,3),np.uint8)
        pipeline.decode=lambda strip: ('36C',.99) if len(strip)==20 else ('22170',.99)
        with patch('third_party.PaddleOCR_suite.processors.DBPostProcess') as post, \
             patch('scripts.reviewed_paddle_runtime.propose_rows',return_value=[pixels[:20],pixels[20:]]):
            post.return_value.return_value=([[]],[[]])
            output=pipeline.recognize(pixels,([],None))
        self.assertEqual(output['native_text'],'')
        self.assertEqual(output['text'],'36C22170')
        self.assertEqual(output['source'],'image_rows')

    def test_native_candidate_does_not_call_layout_or_extra_recognition(self):
        pipeline=self.pipeline(False);pixels=np.zeros((50,70,3),np.uint8)
        with patch('third_party.PaddleOCR_suite.processors.DBPostProcess') as post, \
             patch('scripts.reviewed_paddle_runtime.propose_rows') as layout:
            post.return_value.return_value=([[]],[[]])
            output=pipeline.recognize(pixels,([],None))
            layout.assert_not_called()
        self.assertEqual(output['text'],'')


if __name__=='__main__':unittest.main()
