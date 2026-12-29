"""Close the scientific audit honestly; lack of fresh human-labelled test is explicit."""
from pathlib import Path
import json

from .common import ROOT,read,save,sha,config


def run(folder):
    from .statistics import statistics_for_records
    from ocr.data import read_split
    from ocr.metrics import text_scores
    cfg=config();main=read(folder/'results.json');supplement={}
    selected=read(folder/'selected_registry.json')['VietLPR_v1'];seeds=read(folder/'test_seed_stability.json')
    selected_seed=[r for r in seeds['results'] if Path(r['directory']).resolve()==Path(selected['directory']).resolve()]
    main_viet=[r for r in main if r['Model']=='VietLPR_v1'][0]
    if len(selected_seed)!=1 or any(selected_seed[0]['scores'][m]!=main_viet[m] for m in ['ACC','CER']):raise ValueError('Selected seed/full benchmark test predictions differ')
    for model in cfg['models']:
        path=folder/'supplementary'/f'{model}.json'
        if path.exists():
            value=read(path);records=value['details']
            supplement[model]=statistics_for_records(records,[r['group_id'] for r in records],cfg['bootstrap_draws']) if records else {'status':'no_eligible_nonoverlapping_rows'}
    save(folder/'supplementary_results.json',supplement)
    test=read_split(ROOT/cfg['dataset'],'test','det');line_count={r['relative']:len(r['boxes']) for r in test};strata={}
    for model in cfg['models']:
        records=read(folder/'passes'/model/'round_1.json')['details']
        strata[model]={str(n):text_scores([r['prediction'] for r in records if line_count[r['image']]==n],[r['GT'] for r in records if line_count[r['image']]==n]) for n in sorted(set(line_count.values()))}
    save(folder/'test_gt_line_count_strata.json',{'scope':'Descriptive only; GT line counts are never inputs to deployed inference or model selection.','results':strata})
    lpr_review={}
    for name in ['lpr_unwrap_diagnosis','lpr_layout_probe','lpr_layout_probe2']:
        path=folder/'probes'/f'{name}.json'
        if path.exists():lpr_review[name]=read(path)
    report={'status':'complete','main_table':str(folder/'seven_models.md'),'main_results':main,
        'supplementary_scope':read(folder/'supplementary/summary.json'),'supplementary_results':supplement,
        'paired_final_statistics':read(folder/'paired_statistics.json'),
        'deployment_identities':str(folder/'deployment_identities.json'),'validation_diagnostics':str(folder/'validation_diagnostics.json'),
        'blind_label_review_status':read(folder/'label_review/status.json'),
        'quantization_test_results':read(folder/'quantization_test_results.json') if cfg['quantization_enabled'] else None,
        'existing_training_seed_test_summary':{k:v for k,v in read(folder/'test_seed_stability.json').items() if k!='results'},
        'lpr_validation_diagnostics':lpr_review,
        'lpr_diagnostic_disposition':'Keep the trained whole-plate pipeline: all tested image-only layout alternatives were worse on complete validation. GT crop probes are diagnostics, not deployed candidates or strict capacity bounds, because they change crop distribution. A row-wise/variable-length retraining proposal would need its own explicit budget; it was not run beyond the retained trial caps.',
        'test_layout_strata':str(folder/'test_gt_line_count_strata.json'),
        'prior_interrupted_test_exposure':read(folder/'validation_layout_diagnostic_stop.json') if (folder/'validation_layout_diagnostic_stop.json').exists() else None,
        'completed':['Immutable B0 snapshot and unified selected registry','Dataset group/pixel/source-curation audit','Corrected boundary uncertainty and paired grouped statistics',
            'Val-only stage/operator profiling','Pinned English/Latin candidate export/parity or explicit exclusion','Bounded validation-only pipeline selection',
            'Controlled geometry ablation and existing training-seed summaries','Selected-source train-calibrated quantization assessment','35 production FP32 CPU benchmark passes','Earlier v2 supplementary regression',
            'Validation error strata and complete deployment identities','Blind 128-image review packet prepared; human review pending'],
        'limitations':['Neither the current test nor v2 is an untouched fresh holdout.','Pretraining overlap is unknown for pretrained public models.',
            'Source labels were not independently reviewed by two humans in this automated run.','Training/tuning budgets differ between families; no global optimality claim.',
            'FPS denotes serial cropped-plate throughput, not full video ALPR or energy efficiency.'],
        'training_budget':'No extra train beyond previous authorized caps; see selection and diagnostic reports for any remaining proposed training work.',
        'cleanup':read(folder/'cleanup_report.json') if (folder/'cleanup_report.json').exists() else {'status':'not_requested'},
        'claim':cfg['claim']}
    save(folder/'handoff.json',report)
    (folder/'README.txt').write_text('Scientific OCR release\n\nMain table: '+str(folder/'seven_models.md')+'\n\nLimitations:\n'+'\n'.join('- '+x for x in report['limitations'])+'\n',encoding='utf-8')
    return report
