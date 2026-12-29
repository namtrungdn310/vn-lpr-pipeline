"""Notebook benchmark entry retaining the fixed protocol and reviewed runtime."""
from ocr.config import ROOT
from ocr.adaptation.vnlp_notebook import with_profile,select_profile
from ocr.adaptation.common import directory,read_json
from ocr.adaptation.notebook import run


def verify_reviews():
    """Do not open test until every Paddle validation review is complete."""
    final_policy=ROOT/'configs/ocr/vnlp_final_review.json'
    if final_policy.exists() and read_json(final_policy).get('enabled'):
        from scripts.vnlp_tail_review import ensure_complete
        ensure_complete()
    from scripts.review_paddle_inference import POLICY,digest
    from scripts.reviewed_paddle_runtime import source_hashes
    from scripts.paddle_guarded_runtime import POLICY as GUARD_POLICY
    from scripts.paddle_native_rows_runtime import POLICY as ROW_POLICY,source_hashes as native_source_hashes
    from ocr.adaptation.common import settings
    missing=[m['name'] for m in settings()['models'] if not (directory(m['name'])/'selection.json').exists()]
    if missing:raise ValueError('Model selection incomplete: '+', '.join(missing))
    extra_policy=ROOT/'configs/ocr/pp6_inference_research.json'
    if extra_policy.exists() and read_json(extra_policy).get('enabled'):
        from scripts.pp6_inference_research import ensure_complete
        ensure_complete()  # Final test waits for the explicitly authorized extra study.
    for model in settings()['models']:
        if model['family']!='paddle':continue
        root=ROOT/'runs/ocr_vnlp/tuning/53d06accc364f06f'/model['name']/'inference_reviews'
        completed=[]
        for marker in root.glob('*/complete.json'):
            record=read_json(marker);report=record['report']
            if report['policy_sha256']==digest(POLICY) and report['runtime_source_hashes']==source_hashes():
                completed.append(report)
        if not completed:raise ValueError(f"Validation inference review incomplete: {model['name']}")
        selected=read_json(directory(model['name'])/'selection.json')['val_scores']
        selection=read_json(directory(model['name'])/'selection.json')
        extra=selection.get('quality_checks',{}).get('pp6_inference_research')
        rec_confirmation=selection.get('quality_checks',{}).get('rec_full_confirmation')
        native_parent_scores=selected
        if rec_confirmation:
            if model['name']!='PP-OCRv5_mobile':raise ValueError('Unexpected retained-REC confirmation model')
            from scripts.publish_pp5_rec_confirmation import verify_selection
            native_parent_scores=verify_selection(selection)
        if extra:
            from scripts.pp6_inference_research import code_identity
            if extra['code_identity']!=code_identity() or extra['selected_scores']!=selected or extra['test_used']:
                raise ValueError('PP6 extra research selection/code differs')
            native_parent_scores=extra['baseline_scores']
        row_root=root.parent/'native_quad_reviews';row_reports=[]
        def row_results():
            records=[]
            for marker in row_root.glob('*/complete.json'):
                report=read_json(marker)['report']
                if (report['policy_sha256']==digest(ROW_POLICY)
                        and report['source_hashes']==native_source_hashes()
                        and report['review_code_sha256']==digest(ROOT/'scripts/study_paddle_native_rows.py')
                        and report['selected_scores']==native_parent_scores):records.append(report)
            return records
        row_reports=row_results()
        if not row_reports:
            from scripts.study_paddle_native_rows import review
            review(root.parent/'component_request.json',publish=True)
            selected=read_json(directory(model['name'])/'selection.json')['val_scores']
            if not extra and not rec_confirmation:native_parent_scores=selected
            row_reports=row_results()
        if not row_reports:raise ValueError(f"Row refinement validation incomplete: {model['name']}")
        guard_root=root.parent/'confidence_guard_reviews';guards=[]
        for marker in guard_root.glob('*/complete.json'):
            report=read_json(marker)['report']
            if (report['policy_sha256']==digest(GUARD_POLICY)
                    and report['guard_runtime_sha256']==digest(ROOT/'scripts/paddle_guarded_runtime.py')
                    and report['review_code_sha256']==digest(ROOT/'scripts/review_paddle_confidence_guard.py')
                    and any(r['guard_parent_scores']==report['selected_scores'] for r in row_reports)):guards.append(report)
        if not guards:raise ValueError(f"Confidence safeguard validation incomplete: {model['name']}")
        if not any(g['baseline_scores']==(r['winner']['scores'] if r['improves_baseline'] else r['baseline_scores']) for g in guards for r in completed):
            raise ValueError(f"Selected artifact does not match inference review: {model['name']}")


@with_profile
def benchmark(resume=True):
    select_profile()
    verify_reviews()
    final_policy=ROOT/'configs/ocr/vnlp_final_review.json'
    if final_policy.exists() and read_json(final_policy).get('enabled'):
        return run(ROOT/'.venv-benchmark/Scripts/python.exe',str(ROOT/'scripts/vietlpr_paper_benchmark.py'),'run')
    arguments=[str(ROOT/'scripts/vnlp_runtime_module.py'),'ocr.adaptation.benchmark','run']
    active=directory()/'active_benchmark.json'
    if resume and active.is_file():arguments+=['--run-dir',read_json(active)['run_dir']]
    return run(ROOT/'.venv-benchmark/Scripts/python.exe',*arguments)
