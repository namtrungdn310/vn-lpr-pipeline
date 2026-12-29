"""CPU-only strict export of an already trained latest DET checkpoint."""
import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source-profile',required=True);parser.add_argument('--source-folder',required=True);parser.add_argument('--run-dir',required=True);args=parser.parse_args()
    source=Path(args.source_folder);run=Path(args.run_dir);name='PP-OCRv6_small';target=run/name
    allowed=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f/PP-OCRv6_small/extra_inference_reviews'
    if not run.resolve().is_relative_to(allowed.resolve()):raise ValueError('Export variant escaped research storage')
    cfg=json.loads(Path(args.source_profile).read_text(encoding='utf-8'));original=copy.deepcopy(cfg)
    cfg['run_dir']=run.relative_to(ROOT).as_posix();cfg['trial_context']={'model':name,'trial':'export_latest_det_only','attempt':0,'smoke':False,
        'spec':{'additional_training_trials':0,'source_profile':str(args.source_profile),'checkpoint':'latest'}}
    profile=run/'profile.json';run.mkdir(parents=True,exist_ok=True)
    if profile.exists() and json.loads(profile.read_text(encoding='utf-8'))!=cfg:raise ValueError('Export variant profile changed')
    profile.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.environ['VN_LPR_OCR_CONFIG']=str(profile)
    from ocr.adaptation.common import validate_frozen,freeze,digest
    from ocr.config import save_json
    if (target/'frozen.json').exists():validate_frozen(name);print('LATEST_DET_EXPORT_REUSED',target,flush=True);return
    state=pickle.loads((source/'det/latest.states').read_bytes())
    for task in ['det','rec']:
        (target/task).mkdir(parents=True,exist_ok=True);shutil.copy2(source/f'{task}.yml',target/f'{task}.yml')
    shutil.copy2(source/'det/latest.pdparams',target/'det/best_accuracy.pdparams')
    shutil.copy2(source/'rec/best_accuracy.pdparams',target/'rec/best_accuracy.pdparams')
    provenance={'additional_training_trials':0,'gpu_training_started':False,'native_training_profile':original,'source_profile':str(args.source_profile),
        'source_folder':str(source),'det_checkpoint_epoch':state['epoch'],'det_checkpoint_sha256':digest(source/'det/latest.pdparams'),
        'rec_checkpoint_sha256':digest(source/'rec/best_accuracy.pdparams'),'purpose':'Export an existing DET checkpoint for validation-only inference selection.'}
    from scripts.paddle_export_compat import install
    install()
    # Keep parity inference bounded while the independent GPU trainer runs.
    # Accuracy gates, FP32 and ORT graph optimization remain unchanged.
    import onnxruntime as ort
    original_session=ort.InferenceSession
    def bounded_session(*args,**kwargs):
        if len(args)<2 and 'sess_options' not in kwargs:
            options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
            options.add_session_config_entry('session.intra_op.allow_spinning','0')
            kwargs['sess_options']=options
        return original_session(*args,**kwargs)
    ort.InferenceSession=bounded_session
    from ocr.adaptation.paddle import export
    frozen=export(name)
    save_json(target/'onnx/checkpoint_variant.json',provenance)
    details=copy.deepcopy(frozen['details']);details['checkpoint_variant']=provenance;freeze(name,details);validate_frozen(name)
    print('LATEST_DET_EXPORT_PASSED',target,'epoch',state['epoch'],flush=True)


if __name__=='__main__':main()
