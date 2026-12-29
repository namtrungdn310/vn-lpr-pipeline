import copy
from pathlib import Path
import unittest
import json
import tempfile
from unittest.mock import patch

from scripts.review_completed_vnlp import polish_config
from scripts import vnlp_completed_review_workflow as workflow


class CompletedReviewTests(unittest.TestCase):
    def test_supplement_changes_only_output_budget_and_learning_rates(self):
        original={"dataset":"fixed-dataset","seed":42,"model":{"width":1},
                  "train":{"det_epochs":200,"rec_epochs":200,"det_lr":.002,"rec_lr":.0015,
                           "det_batch":16,"rec_batch":64,"amp":True,"patience":20},
                  "postprocess":{"threshold":.3}}
        before=copy.deepcopy(original)
        cfg=polish_config(original,Path('review/trial'),.1)
        self.assertEqual(original,before)
        self.assertEqual(cfg['model'],original['model'])
        self.assertEqual(cfg['postprocess'],original['postprocess'])
        self.assertEqual(cfg['dataset'],original['dataset'])
        self.assertEqual(cfg['seed'],42)
        self.assertEqual((cfg['train']['det_batch'],cfg['train']['rec_batch']),(16,64))
        self.assertTrue(cfg['train']['amp'])
        self.assertEqual((cfg['train']['det_epochs'],cfg['train']['rec_epochs']),(30,30))
        self.assertAlmostEqual(cfg['train']['det_lr'],.0002)
        self.assertAlmostEqual(cfg['train']['rec_lr'],.00015)

    def test_supplement_does_not_expand_search_beyond_predeclared_rates(self):
        with self.assertRaises(ValueError):
            polish_config({},Path('review/trial'),1)

    def test_restart_after_publication_does_not_retrain_hybrid_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            marker=out/'review_complete.json'
            marker.write_text(json.dumps({'status':'publishing'}),encoding='utf-8')
            frozen={'details':{'completed_review':{'report':str(marker)}}}
            with (patch.object(workflow,'OUT',out),
                  patch('scripts.vnlp_user_selection.reuse_user_pin',return_value=False),
                  patch('ocr.adaptation.common.validate_frozen',return_value=frozen),
                  patch.object(workflow,'recover_paddle') as recover,
                  patch.object(workflow,'_run') as runner):
                workflow.run_review()
                recover.assert_called_once()
                runner.assert_not_called()
                self.assertEqual(json.loads(marker.read_text())['status'],'complete')

    def test_user_selection_skips_all_automatic_review_training(self):
        with patch('scripts.vnlp_user_selection.reuse_user_pin',return_value=True),patch.object(workflow,'recover_paddle') as recover,patch.object(workflow,'_run') as runner:
            workflow.run_review()
            recover.assert_called_once()
            runner.assert_not_called()
