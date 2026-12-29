import hashlib
from pathlib import Path
import unittest

import cv2
import numpy as np
from third_party.PaddleOCR_suite.processors import DBPostProcess


class ContourScoringTests(unittest.TestCase):
    def test_contour_scoring_rejects_background_outside_nonrectangular_text_region(self):
        probability=np.zeros((40,60),np.float32)
        contour=np.int32([[[5,5]],[[50,5]],[[50,12]],[[12,12]],[[12,30]],[[5,30]]])
        cv2.fillPoly(probability,[contour],.95)
        before=contour.copy();post=DBPostProcess(score_mode='slow')
        self.assertAlmostEqual(post.box_score_slow(probability,contour),.95,places=6)
        rectangle=np.float32([[5,5],[50,5],[50,30],[5,30]])
        self.assertLess(post.box_score_fast(probability,rectangle),.6)
        np.testing.assert_array_equal(contour,before)
        boxes,scores=post([probability[None,None]],np.float32([[40,60,1,1]]))
        self.assertGreater(len(boxes[0]),0)

    def test_processor_version_mismatch_is_rejected(self):
        import third_party.PaddleOCR_suite.processors as module
        digest=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        DBPostProcess(processor_sha256=digest)
        with self.assertRaisesRegex(ValueError,'source differs'):DBPostProcess(processor_sha256='wrong')

if __name__=='__main__':unittest.main()
