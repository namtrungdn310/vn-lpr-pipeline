"""The seven named comparison entries, selected exclusively from validation."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def registry():
    from scripts.vnlp_tail_review import ensure_complete
    from ocr.adaptation.common import validate_frozen
    from ocr.metrics import text_scores
    from ocr.data import read_split,split_signature
    tail=ensure_complete();cfg=read(ROOT/'configs/ocr/vnlp_training.json')
    rows=read_split(ROOT/cfg['dataset'],'val','det')
    result={m['name']:{'directory':str(ROOT/'runs/ocr_vnlp'/m['name']),'adapter':'canonical','kind':'original_seven',
        'validation_scores':read(ROOT/'runs/ocr_vnlp'/m['name']/'selection.json')['val_scores']} for m in cfg['models']}
    for name in result:validate_frozen(name)
    for name,review in tail['reports'].items():
        selected=review['selected'];folder=Path(selected['directory'])
        if result[name]['validation_scores']!=review['baseline_scores']:raise ValueError('A tail-review parent selection changed; rerun validation before timing')
        if review['val_signature']!=split_signature(rows):raise ValueError('Tail selection dataset changed')
        if selected.get('fresh_full_validation_verified'):
            if sha(selected['validation_ledger'])!=selected['validation_ledger_sha256']:raise ValueError('Tail selection validation record changed')
            ledger=read(selected['validation_ledger'])['rows']
            if len(ledger)!=len(rows):raise ValueError('Tail selection validation is incomplete')
            for i,row in enumerate(rows):
                if (ledger[str(i)]['relative'],ledger[str(i)]['reference'])!=(row['relative'],row['text']):raise ValueError('Tail validation labels/order changed')
            score=text_scores([ledger[str(i)]['prediction'] for i in range(len(rows))],[row['text'] for row in rows])
            if score!=selected['scores']:raise ValueError('Tail selection scores differ from complete validation')
            for file,value in selected['files'].items():
                if sha(folder/'onnx'/file)!=value:raise ValueError('Tail selected inference artifact changed')
        result[name].update(directory=str(folder),adapter=selected['adapter'],validation_scores=selected['scores'],tail_review=review)
    research=read(ROOT/'runs/ocr_vnlp/research/paper_vietlpr/research_complete.json')
    candidates=[r for r in research['results'] if r['category']=='original_architecture' and r['status']=='complete' and not r['test_used']]
    maximum=max(r['scores']['correct'] for r in candidates)
    chosen=min([r for r in candidates if r['scores']['correct']>=maximum-1],key=lambda r:(r['scores']['CER'],-r['scores']['ACC']))
    folder=Path(chosen['run_dir']);complete=read(folder/'complete.json')
    if complete['scores']!=chosen['scores'] or complete['category']!='original_architecture':raise ValueError('VietLPR selected research result changed')
    predictions=read(folder/'predictions.json')
    if len(predictions)!=len(rows) or any((p['relative'],p['reference'])!=(r['relative'],r['text']) for p,r in zip(predictions,rows)):
        raise ValueError('VietLPR validation identity differs')
    if text_scores([p['prediction'] for p in predictions],[r['text'] for r in rows])!=chosen['scores']:
        raise ValueError('VietLPR selected score differs from recorded validation')
    for task in ['det','rec']:
        if sha(folder/'onnx'/f'{task}.onnx')!=complete['onnx_sha256'][task]:raise ValueError('VietLPR selected weights changed')
    result['VietLPR_v1'].update(directory=str(folder),adapter='geometry',validation_scores=chosen['scores'],
        validation_selection=chosen,architecture='Original VietLPR_v1; optimized training and versioned image-only geometry',
        historical_control=str(ROOT/'runs/ocr_vnlp/VietLPR_v1'),
        historical_control_note='The earlier explicit CER 0.298% pair is preserved as a historical control, outside the seven-entry benchmark.')
    if len(result)!=7 or sum(name.startswith('VietLPR') for name in result)!=1:raise ValueError('The final comparison requires exactly seven entries and one VietLPR')
    return result


def comparison():
    """Notebook 10 reads the same seven-entry result as the background runner."""
    paper=ROOT/'runs/ocr_vnlp/research/paper_vietlpr/paper_benchmark'
    if (paper/'seven_models.md').exists():return (paper/'seven_models.md').read_text(encoding='utf-8')
    if (paper/'state.json').exists():
        value=read(paper/'state.json')
        if value.get('status')=='running':
            completed=len(list((paper/'passes').glob('*/round_*.json')))
            return f"Đang benchmark **{value.get('model')}**, vòng **{value.get('round')}/5** — đã lưu **{completed}/35 lượt** cho đúng 7 model."
    active=ROOT/'runs/ocr_vnlp/research/tail_validation_review/active.json'
    if active.exists():
        state=Path(read(active)['run_dir'])/'state.json'
        if state.exists():
            value=read(state)
            return f"Đang kiểm tra validation: **{value.get('model')}** — {value.get('phase')} — **{value.get('progress_percent',0):.2f}% của bước hiện tại**. Bảng chính sẽ có đúng 7 model, gồm một VietLPR đã chọn."
    return 'Chưa hoàn thành bảng benchmark 7 model.'
