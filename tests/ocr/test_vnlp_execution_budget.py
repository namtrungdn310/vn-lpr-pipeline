import copy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import vnlp_budgeted_search as budgeted


class BudgetTests(unittest.TestCase):
    def test_budget_is_one_for_both_mobiles_and_two_for_other_unfinished_models(self):
        policy=budgeted.load_policy()
        for name in ['PP-OCRv4_mobile','PP-OCRv5_mobile']:
            self.assertEqual(policy['models'][name],{'initial_indices':[1],'adaptive_trials':0})
        for name in ['PP-OCRv6_small','PP-OCRv6_tiny','LPRNet_VN']:
            self.assertEqual(policy['models'][name],{'initial_indices':[1,2],'adaptive_trials':0})

    def test_two_trial_budget_never_requests_the_third_configuration(self):
        from ocr.adaptation import search
        policy=budgeted.load_policy();plan=json.loads((budgeted.ROOT/'configs/ocr/vnlp_automation.json').read_text())
        for name in ['PP-OCRv6_small','PP-OCRv6_tiny','LPRNet_VN']:
            def result(*args):
                return {'status':'complete','spec':args[3],'scores':{'ACC':99.,'CER':.1},'folder':args[5]}
            with tempfile.TemporaryDirectory() as tmp:
                family='lprnet' if name=='LPRNet_VN' else 'paddle'
                with patch.object(search,'study',return_value=({'models':[{'name':name,'family':family}]},plan,policy['base_study_id'],Path(tmp))), \
                     patch('ocr.paddle_suite_state.model_lock',return_value=nullcontext()), \
                     patch('ocr.adaptation.common.directory',return_value=Path(tmp)/'canonical'), \
                     patch.object(search,'run_trial',side_effect=result) as run_trial, \
                     patch('ocr.adaptation.quality.prepare_baseline',return_value={'baseline_only':True}), \
                     patch('ocr.adaptation.quality.select_paddle',side_effect=lambda name,trials,*args:trials[0]), \
                     patch.object(search,'promote',return_value={'details':{}}):
                    budgeted.optimize_model(name)
                self.assertEqual([c.args[5] for c in run_trial.call_args_list],['smoke','initial_1','initial_2'])
                saved=json.loads((Path(tmp)/name/'execution_budget_complete.json').read_text())
                self.assertIn('initial_3',saved['excluded_trial_directories'])

    def test_completed_mobile_is_retained_across_change_to_other_model_budgets(self):
        from ocr.adaptation import search
        policy=budgeted.load_policy();name='PP-OCRv4_mobile'
        old=copy.deepcopy(policy)
        for model in ['PP-OCRv6_small','PP-OCRv6_tiny','LPRNet_VN']:old['models'][model]['initial_indices']=[1,2,3]
        frozen={'details':{'study_id':policy['base_study_id'],'search_plan':{
            'execution_budget_override':{'sha256':'previous_budget','policy':old}}}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'canonical').mkdir();(root/'canonical/frozen.json').write_text('{}')
            with patch.object(search,'study',return_value=({}, {},policy['base_study_id'],root)), \
                 patch('ocr.paddle_suite_state.model_lock',return_value=nullcontext()), \
                 patch('ocr.adaptation.common.directory',return_value=root/'canonical'), \
                 patch('ocr.adaptation.common.validate_frozen',return_value=frozen), \
                 patch.object(search,'run_trial') as run_trial:
                self.assertEqual(budgeted.optimize_model(name),frozen);run_trial.assert_not_called()
            self.assertTrue((root/name/'execution_budget_reuse.json').exists())

    def test_completed_models_are_validated_without_launching_training(self):
        from ocr.adaptation import search
        policy=budgeted.load_policy()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['VietLPR_v1','CCT_S_VN']:
                frozen={'details':{'study_id':policy['base_study_id']}}
                with patch.object(search,'study',return_value=({}, {},policy['base_study_id'],Path(tmp))), \
                     patch('ocr.paddle_suite_state.model_lock',return_value=nullcontext()), \
                     patch('ocr.adaptation.common.validate_frozen',return_value=frozen), \
                     patch.object(search,'run_trial') as run_trial:
                    self.assertEqual(budgeted.optimize_model(name),frozen);run_trial.assert_not_called()

    def test_completed_first_trial_is_reused_and_partial_second_trial_is_excluded(self):
        from ocr.adaptation import search
        policy=budgeted.load_policy();plan=json.loads((budgeted.ROOT/'configs/ocr/vnlp_automation.json').read_text())
        original=copy.deepcopy(plan);name='PP-OCRv4_mobile'
        def result(*args):
            number=args[5]
            return {'status':'complete','spec':args[3],'scores':{'ACC':99.,'CER':.1},'folder':number}
        with tempfile.TemporaryDirectory() as tmp:
            base={'models':[{'name':name,'family':'paddle'}]};root=Path(tmp)
            (root/name/'initial_2').mkdir(parents=True)
            with patch.object(search,'study',return_value=(base,plan,policy['base_study_id'],root)), \
                 patch('ocr.paddle_suite_state.model_lock',return_value=nullcontext()), \
                 patch('ocr.adaptation.common.directory',return_value=root/'canonical'), \
                 patch.object(search,'run_trial',side_effect=result) as run_trial, \
                 patch('ocr.adaptation.quality.prepare_baseline',return_value={'baseline_only':True}), \
                 patch('ocr.adaptation.quality.select_paddle',side_effect=lambda name,trials,*args:trials[0]), \
                 patch.object(search,'promote',return_value={'details':{}}) as promote:
                budgeted.optimize_model(name)
                self.assertEqual([c.args[5] for c in run_trial.call_args_list],['smoke','initial_1'])
                effective=promote.call_args.args[3]
                self.assertEqual(effective['initial_trials_per_model'],1)
                self.assertEqual(effective['adaptive_trials_per_model'],0)
                self.assertEqual(effective['execution_budget_override']['policy'],policy)
                self.assertEqual(plan,original)

    def test_extra_adaptive_training_cannot_sneak_back_into_the_budget(self):
        value=budgeted.load_policy();value['models']['PP-OCRv5_mobile']['adaptive_trials']=1
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'policy.json';path.write_text(json.dumps(value))
            with patch.object(budgeted,'POLICY',path):
                with self.assertRaisesRegex(ValueError,'Unexpected per-model budget'):budgeted.load_policy()


if __name__=='__main__':unittest.main()
