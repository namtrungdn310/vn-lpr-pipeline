import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.vnlp_budget_gate import enforce,HANDOFF_EXIT


class BudgetGateTests(unittest.TestCase):
    def config(self,trial,**updates):
        context={'model':'PP-OCRv6_small','trial':trial,'smoke':False,**updates}
        return {'run_dir':f'runs/ocr_vnlp/tuning/53d06accc364f06f/PP-OCRv6_small/{trial}/attempt_0','trial_context':context}

    def test_old_controller_is_blocked_before_third_native_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.json';p.write_text(json.dumps(self.config('initial_3')))
            with self.assertRaises(SystemExit) as stopped:enforce('ocr.adaptation.suite',['run','--model','PP-OCRv6_small'],config_path=p)
            self.assertEqual(stopped.exception.code,HANDOFF_EXIT)
            record=json.loads((p.parent/'budget_excluded.json').read_text())
            self.assertFalse(record['gpu_training_started']);self.assertEqual(record['allowed_indices'],[1,2])

    def test_active_second_trial_smoke_and_export_are_not_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.json'
            for trial,updates,action in [('initial_2',{},'run'),('smoke',{'smoke':True},'run'),('initial_3',{},'export')]:
                p.write_text(json.dumps(self.config(trial,**updates)))
                enforce('ocr.adaptation.suite',[action],config_path=p)
            self.assertFalse((p.parent/'budget_excluded.json').exists())

    def test_other_studies_are_outside_the_live_budget_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.json';value=self.config('initial_3');value['run_dir']='runs/another_study/initial_3'
            p.write_text(json.dumps(value));enforce('ocr.adaptation.suite',['run'],config_path=p)
            self.assertFalse((p.parent/'budget_excluded.json').exists())


if __name__=='__main__':unittest.main()
