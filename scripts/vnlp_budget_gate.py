"""Honor the live execution cap at a native-run boundary, including older controllers."""
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
HANDOFF_EXIT=75


def enforce(module,arguments,*,config_path=None,policy_path=None):
    if module!='ocr.adaptation.suite' or not arguments or arguments[0] not in ('run','train'):return
    config_path=config_path or os.environ.get('VN_LPR_OCR_CONFIG')
    if not config_path:return
    config=json.loads(Path(config_path).read_text(encoding='utf-8'))
    context=config.get('trial_context',{})
    if not context or context.get('smoke'):return
    policy=json.loads(Path(policy_path or ROOT/'configs/ocr/vnlp_execution_budget.json').read_text(encoding='utf-8'))
    scope=f"runs/ocr_vnlp/tuning/{policy['base_study_id']}/"
    if not config.get('run_dir','').replace('\\','/').startswith(scope):return
    name=context['model'];trial=context['trial'];budget=policy['models'].get(name,{})
    if not trial.startswith('initial_') or budget.get('reuse_completed'):return
    index=int(trial.split('_')[1])
    if index in budget['initial_indices']:return
    from ocr.config import save_json
    save_json(Path(config_path).parent/'budget_excluded.json',{'status':'excluded_before_native_training',
        'reason':'User reduced the live execution budget; hand control to the updated controller.',
        'name':name,'trial':trial,'allowed_indices':budget['initial_indices'],'gpu_training_started':False,
        'handoff_exit':HANDOFF_EXIT,'selection_split':'val','test_used':False})
    print('USER_BUDGET_HANDOFF',name,trial,'not started; allowed',budget['initial_indices'],flush=True)
    raise SystemExit(HANDOFF_EXIT)
