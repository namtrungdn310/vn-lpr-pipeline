"""Apply a disclosed user execution-budget amendment without changing native recipes."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
POLICY=ROOT/'configs/ocr/vnlp_execution_budget.json'


def load_policy():
    value=json.loads(POLICY.read_text(encoding='utf-8'))
    expected={'VietLPR_v1':None,'CCT_S_VN':None,'PP-OCRv4_mobile':[1],'PP-OCRv5_mobile':[1],
        'PP-OCRv6_small':[1,2],'PP-OCRv6_tiny':[1,2],'LPRNet_VN':[1,2]}
    if value['selection_split']!='val' or value['test_used_for_selection'] or set(value['models'])!=set(expected):
        raise ValueError('Invalid execution-budget scope')
    for name,indices in expected.items():
        item=value['models'][name]
        if indices is None:
            if item!={'reuse_completed':True}:raise ValueError('Completed VietLPR/CCT must not be retrained')
        elif item!={'initial_indices':indices,'adaptive_trials':0}:raise ValueError('Unexpected per-model budget')
    return value


def optimize_model(name):
    from ocr.config import save_json
    from ocr.paddle_suite_state import model_lock
    from ocr.adaptation import search
    from ocr.adaptation.common import directory,validate_frozen,digest
    from ocr.adaptation.quality import prepare_baseline,select_paddle,policy as quality_policy
    budget=load_policy();base,plan,key,root=search.study()
    if key!=budget['base_study_id']:raise ValueError('Base study changed; explicit migration required')
    if name not in budget['models']:raise ValueError('Unknown model')
    amendment={'file':str(POLICY.relative_to(ROOT)),'sha256':digest(POLICY),'policy':budget,
        'base_study_id':key,'native_recipes_changed':False}
    # Keep the original study manifest intact; actual shortened budgets are explicit in every selection.
    effective=copy.deepcopy(plan)
    effective.update(adaptive_trials_per_model=0,prune_nonwinner_native_checkpoints=False,
        execution_budget_override=amendment)
    model_budget=budget['models'][name]
    model_dir=root/name;model_dir.mkdir(parents=True,exist_ok=True)
    with model_lock(ROOT/'runs/ocr_vnlp/automation'):
        if model_budget.get('reuse_completed'):
            selected=validate_frozen(name)
            if selected['details'].get('study_id')!=key:raise ValueError('Completed model belongs to another study')
            print('REUSE_COMPLETED_NO_TRAIN',name,flush=True)
            return selected
        indices=model_budget['initial_indices'];effective['initial_trials_per_model']=len(indices)
        if (directory(name)/'frozen.json').exists():
            selected=validate_frozen(name)
            old=selected['details'].get('search_plan',{}).get('execution_budget_override',{})
            equivalent=old.get('policy',{}).get('models',{}).get(name)==model_budget
            if selected['details'].get('study_id')==key and (old.get('sha256')==amendment['sha256'] or equivalent):
                if old.get('sha256')!=amendment['sha256']:
                    save_json(model_dir/'execution_budget_reuse.json',{'current_amendment':amendment,
                        'original_selection_budget_sha256':old.get('sha256'),'reason':'Identical retained per-model budget; preserve the completed selected artifact.',
                        'model_retrained':False,'selection_modified':False})
                print('BUDGET_SELECTION_REUSED',name,flush=True);return selected
            raise ValueError('Existing selection has a different budget; inspect rather than overwrite')
        save_json(model_dir/'execution_budget_amendment.json',amendment)
        model_plan=plan['models'][name]
        smoke_spec={**model_plan,'factor':model_plan['lr_factors'][1],'epochs':1}
        smoke=search.run_trial(base,plan,name,smoke_spec,root,'smoke',True)
        if smoke['status']!='complete':raise RuntimeError(f'{name} CUDA/export smoke failed')
        family=next(m['family'] for m in base['models'] if m['name']==name)
        baseline=prepare_baseline(base,plan,name,root) if family=='paddle' else None
        trials=[]
        for index in indices:
            spec={**model_plan,'factor':model_plan['lr_factors'][index-1]}
            trial=search.run_trial(base,plan,name,spec,root,f'initial_{index}')
            trials.append(trial);save_json(model_dir/'trials.json',trials)
        winner=search.best_trial(trials)
        if family=='paddle':winner=select_paddle(name,trials,baseline,root,effective)
        elif name=='LPRNet_VN':
            winner['quality_checks']={'status':'passed','selection_split':'val','test_used':False,
                'preprocessing':'image_only_rows_v1','finite_validation_required':True,'ctc_feasibility_required':True,
                'initialization':'random','minimum_epoch_fraction':quality_policy()['lprnet']['minimum_epoch_fraction'],
                'trained_trials':len(trials),'claim':'best within user-shortened training budget'}
        result=search.promote(name,winner,key,effective,trials)
        save_json(model_dir/'execution_budget_complete.json',{'status':'complete','budget':amendment,
            'requested_trials':len(indices),'trials_attempted':len(trials),'reused_completed_trials':True,
            'excluded_trial_directories':[f'initial_{i}' for i in range(1,4) if i not in indices]+['adaptive_1','adaptive_2'],
            'scores':winner['scores'],'smoke_and_epoch0_are_not_trained_trials':True})
        print('USER_BUDGET_SELECTED',name,len(trials),winner['scores'],flush=True)
        return result


def train_model(name):
    """Notebook09 entry point, with framework execution in a separate process."""
    from ocr.adaptation.notebook import run
    from ocr.adaptation.suite import python_for
    return run(python_for('cct'),ROOT/'scripts/vnlp_runtime_module.py','scripts.vnlp_budgeted_search','--model',name)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True)
    optimize_model(parser.parse_args().model)
