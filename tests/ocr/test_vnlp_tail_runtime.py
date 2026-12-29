import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.vnlp_tail_runtime import lpr_data,lpr_decode


class TailReviewTests(unittest.TestCase):
    def test_lprnet_last_blank_and_repeated_characters(self):
        # A, blank, A, B, B, blank -> AAB. Blank is LAST in native LPRNet.
        chars='AB-';output=np.full((1,3,6),-12.,np.float32)
        for t,index in enumerate([0,2,0,1,1,2]):output[0,index,t]=12.
        self.assertEqual(lpr_decode(output,chars,'greedy'),'AAB')
        self.assertEqual(lpr_decode(output,chars,'beam5'),'AAB')

    def test_trained_recipe_preserves_the_exact_training_input(self):
        from ocr.adaptation.quality_preprocessing import lprnet_input
        rng=np.random.default_rng(42);runtime={'preprocessing':'image_only_rows_v1'}
        for shape in [(60,70,3),(30,180,3)]:
            pixels=rng.integers(0,256,shape,dtype=np.uint8)
            np.testing.assert_array_equal(lpr_data(pixels,runtime,{'input_mode':'trained'}),lprnet_input(pixels,runtime))

    def test_nonfinite_lprnet_cannot_be_published(self):
        with self.assertRaisesRegex(ValueError,'Nonfinite'):
            lpr_decode(np.full((1,3,4),np.nan),'AB-','beam5')

    def test_missing_review_blocks_final_benchmark(self):
        from scripts import vnlp_tail_review as review
        with tempfile.TemporaryDirectory() as tmp,patch.object(review,'run_directory',return_value=Path(tmp)):
            with self.assertRaisesRegex(ValueError,'incomplete'):review.ensure_complete()


if __name__=='__main__':unittest.main()
