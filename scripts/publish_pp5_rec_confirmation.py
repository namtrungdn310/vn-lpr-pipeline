"""Publish a fully validated retained PP5 REC, preserving its native review.

No training or test access. The independent 128-plate shortlist is retained as
provenance; this full-validation confirmation supersedes its REC selection.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
NAME='PP-OCRv5_mobile'
STUDY=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/NAME
AUDIT=ROOT/'runs/ocr_vnlp/audits/paddle_fairness'/NAME/'rec_full_confirmation'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_evaluation(evaluation):
    """Verify the recorded full validation against unchanged sources and labels."""
    from ocr.data import read_split,split_signature
    from ocr.metrics import text_scores
    from scripts.paddle_native_rows_runtime import source_hashes
    manifest=evaluation['manifest']
    if (evaluation['status']!='complete' or evaluation['model']!=NAME or evaluation['test_used']
            or evaluation['additional_training_trials'] or evaluation['canonical_changed']):
        raise ValueError('Invalid PP5 confirmation scope')
    for key,path in [('audit_code_sha256','scripts/confirm_pp5_rec_validation.py'),
            ('audit_helper_sha256','scripts/audit_pp5_validation.py'),
            ('resource_helper_sha256','scripts/pp6_inference_research.py')]:
        if manifest[key]!=sha(ROOT/path):raise ValueError('PP5 confirmation source changed: '+path)
    if manifest['runtime_source_hashes']!=source_hashes():raise ValueError('PP5 confirmation runtime changed')
    cfg=read(ROOT/'configs/ocr/vnlp_training.json');rows=read_split(ROOT/cfg['dataset'],'val','det')
    if split_signature(rows)!=manifest['val_signature']:raise ValueError('PP5 confirmation validation changed')
    for result in evaluation['full_validation_results']:
        ledger=read(Path(manifest['run_dir'])/f'{result["mode"]}_validation.json')
        if ledger['val_signature']!=manifest['val_signature'] or len(ledger['rows'])!=len(rows):raise ValueError('Incomplete PP5 confirmation')
        for index,row in enumerate(rows):
            saved=ledger['rows'][str(index)]
            if (saved['relative'],saved['reference'])!=(row['relative'],row['text']):raise ValueError('PP5 confirmation row mismatch')
        scores=text_scores([ledger['rows'][str(i)]['prediction'] for i in range(len(rows))],[row['text'] for row in rows])
        if scores!=result['scores'] or not result['fresh_full_validation_verified']:raise ValueError('PP5 confirmation scores differ')
        if sha(Path(result['folder'])/'onnx/rec.onnx')!=result['rec_sha256']:raise ValueError('PP5 confirmation REC changed')
    return rows


def verify_selection(selection):
    """Called by the benchmark before any test access; return native parent scores."""
    confirmation=selection.get('quality_checks',{}).get('rec_full_confirmation')
    if not confirmation:return selection['val_scores']
    if confirmation['publication_code_sha256']!=sha(__file__):raise ValueError('PP5 publication code changed')
    if sha(AUDIT/'result.json')!=confirmation['evaluation_result_sha256']:raise ValueError('PP5 confirmation report changed')
    evaluation=read(AUDIT/'result.json');verify_evaluation(evaluation)
    winner=evaluation['recommended_candidate']
    if (confirmation['test_used'] or confirmation['additional_training_trials'] or not evaluation['improves_baseline']
            or winner['scores']!=selection['val_scores'] or confirmation['selected_scores']!=selection['val_scores']
            or confirmation['baseline_scores']!=evaluation['baseline_scores']):raise ValueError('PP5 published confirmation differs')
    canonical=ROOT/'runs/ocr_vnlp'/NAME
    if sha(canonical/'onnx/rec.onnx')!=winner['rec_sha256']:raise ValueError('Published PP5 REC differs')
    if sha(canonical/'onnx/det.onnx')!=confirmation['det_sha256']:raise ValueError('Published PP5 DET differs')
    candidate=Path(winner['folder'])
    for file in ['det.onnx','rec.onnx','det.yml','rec.yml','runtime.json']:
        if sha(canonical/'onnx'/file)!=sha(candidate/'onnx'/file):raise ValueError('Published PP5 pipeline differs: '+file)
    return confirmation['baseline_scores']


def publish():
    os.environ['VN_LPR_OCR_CONFIG']=str(ROOT/'configs/ocr/vnlp_training.json')
    from ocr.config import save_json
    from ocr.adaptation.common import validate_frozen,freeze,directory
    from ocr.adaptation.search import profile,study,promote
    from ocr.paddle_suite_state import model_lock
    from scripts.study_paddle_native_rows import better
    evaluation=read(AUDIT/'result.json');verify_evaluation(evaluation)
    winner=evaluation['recommended_candidate']
    if not winner or not better(winner['scores'],evaluation['baseline_scores']):raise ValueError('No fully validated PP5 improvement')
    manifest=evaluation['manifest'];work=Path(manifest['run_dir']);target=directory(NAME)
    revision=work.name
    with model_lock(ROOT/'runs/ocr_vnlp/user_selection'):
        if (target/'frozen.json').exists():
            old=validate_frozen(NAME)
            if old['details'].get('quality_checks',{}).get('rec_full_confirmation',{}).get('revision')==revision:
                verify_selection(read(target/'selection.json'));return read(AUDIT/'publication.json')
            if sha(target/'frozen.json')!=manifest['baseline_frozen_sha256']:raise ValueError('Live PP5 baseline changed')
            baseline=read(STUDY/'component_result.json')
            if baseline['scores']!=evaluation['baseline_scores']:raise ValueError('PP5 baseline scores changed')
            save_json(work/'publication_baseline.json',baseline)
        else:
            saved=read(work/'publication_journal.json');old={'details':saved['old_details']}
            baseline=read(work/'publication_baseline.json')
        _,_,key,_=study()
        if key!='53d06accc364f06f' or old['details']['study_id']!=key:raise ValueError('Original study changed')
        record={'status':'passed','revision':revision,'selection_split':'val','test_used':False,'additional_training_trials':0,
            'publication_code_sha256':sha(__file__),'evaluation_result_sha256':sha(AUDIT/'result.json'),
            'baseline_scores':baseline['scores'],'selected_scores':winner['scores'],
            'fresh_full_validation_verified':True,'validation_samples':len(verify_evaluation(evaluation)),
            'reason':'Confirm both retained finetuned REC modes on full validation after an inconclusive 128-plate shortlist.',
            'selected_mode':winner['mode'],'selected_rec_sha256':winner['rec_sha256'],
            'det_sha256':sha(Path(baseline['folder'])/'onnx/det.onnx'),
            'evaluation_report':str(AUDIT/'result.json'),'timing_benchmark_performed':False,
            'claim':'Best validated retained REC mode; not a global optimum. Additional validation-selection budget disclosed.'}
        folder=Path(winner['folder']);source=Path(winner['rec_source_folder'])
        if sha(folder/'onnx/det.onnx')!=record['det_sha256']:raise ValueError('PP5 confirmation DET changed')
        expected_runtime=copy.deepcopy(read(Path(baseline['folder'])/'onnx/runtime.json'))
        expected_runtime['native_quad_review']['rule']['rec_input_mode']=winner['mode']
        if read(folder/'onnx/runtime.json')!=expected_runtime:raise ValueError('PP5 confirmation altered the pipeline beyond REC input mode')
        with profile(baseline['profile']):parent=validate_frozen(NAME)
        details=copy.deepcopy(parent['details']);quality=copy.deepcopy(baseline['quality_checks'])
        quality['rec_full_confirmation']=record
        quality['selection_before_rec_confirmation']={k:copy.deepcopy(quality.get(k)) for k in ['selected','epoch0_components_selected']}
        if isinstance(quality.get('selected'),dict):quality['selected'].update(rec_index=1,scores=winner['scores'],rec_input_mode=winner['mode'])
        if isinstance(quality.get('epoch0_components_selected'),dict):quality['epoch0_components_selected']['rec']=False
        donor=read(source/'frozen.json');details['quality_checks']=quality
        details['component_training_configs']['rec']=donor['training_config']
        details['conversion_checks']['rec']=donor['details']['conversion_checks']
        details['selected_rec_source']={'folder':str(source),'onnx_sha256':winner['rec_sha256'],'conversion_provenance':donor['details']}
        save_json(folder/'onnx/rec_full_confirmation.json',record)
        with profile(winner['profile']):freeze(NAME,details);validate_frozen(NAME)
        result=copy.deepcopy(baseline);result.update(folder=str(folder),profile=winner['profile'],scores=winner['scores'],quality_checks=quality)
        from ocr.adaptation.search import convergence
        trained=read(source.parent/'result.json')
        result.setdefault('component_convergence',{})['rec']=convergence(trained['curves'],trained['spec']['epochs'],read(ROOT/'configs/ocr/vnlp_automation.json')['late_best_fraction']).get('rec','not_checked')
        result['component_source_folders']=sorted(set([*result.get('component_source_folders',[]),str(source)]))
        save_json(work/'selected_result.json',result)
        if (target/'frozen.json').exists():
            archive=ROOT/'runs/ocr_vnlp/selection_history'/NAME/f'{sha(target/"frozen.json")[:16]}_before_rec_confirmation'
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():raise FileExistsError('PP5 confirmation archive exists')
            save_json(work/'publication_journal.json',{'archive':str(archive),'old_details':old['details']});target.rename(archive)
        else:
            archive=Path(read(work/'publication_journal.json')['archive'])
            if not archive.exists():raise ValueError('PP5 confirmation recovery archive missing')
            if target.exists():target.rename(work/f'partial_publication_{time.time_ns()}')
        try:
            promote(NAME,result,key,old['details']['search_plan'],read(STUDY/'trials.json'));validate_frozen(NAME)
            verify_selection(read(target/'selection.json'))
        except BaseException:
            if target.exists():target.rename(work/f'failed_publication_{time.time_ns()}')
            archive.rename(target);raise
        save_json(STUDY/'component_result.json',result)
        completed=read(STUDY/'execution_budget_complete.json');completed['scores']=winner['scores'];completed['rec_confirmation']=record
        save_json(STUDY/'execution_budget_complete.json',completed)
        published={**record,'canonical_changed':True,'archive':str(archive),'canonical':str(target),'updated':time.time()}
        save_json(work/'publication.json',published);save_json(AUDIT/'publication.json',published)
    from scripts.watch_vnlp_model_result import snapshot,render
    output=ROOT/'runs/ocr_vnlp/audits/model_results'/NAME;state=snapshot(NAME);state['updated']=time.time()
    save_json(output/'status.json',state);(output/'result.txt').write_text(render(state),encoding='utf-8')
    return published


if __name__=='__main__':print(json.dumps(publish()))
