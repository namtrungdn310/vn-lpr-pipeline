"""One hidden resumable controller for the complete scientific audit/release."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import ROOT,root,config,read,save,state,snapshot,cpu,sources


def run():
    from ocr.paddle_suite_state import model_lock
    folder=root()
    with model_lock(folder/'controller'):
        if (folder/'handoff.json').exists():return read(folder/'handoff.json')
        try:
            state(folder,'snapshot');cpu();snapshot(folder)
            from . import data_audit,statistics,profiling,official_variants,candidates,ablation,quantization,benchmark,report,cleanup,evidence,quantization_benchmark,seed_evaluation
            steps=[('data_audit',data_audit.run),('statistics',statistics.run),('profiling',profiling.run),
                ('official_variants',official_variants.prepare),('selection',candidates.run),('ablation',ablation.run)]
            if config()['quantization_enabled']:steps.append(('quantization',quantization.run))
            steps.append(('existing_seeds',seed_evaluation.run))
            steps.append(('benchmark',benchmark.run))
            if config()['quantization_enabled']:steps.append(('quantization_benchmark',quantization_benchmark.run))
            steps.append(('evidence',evidence.run))
            if config()['cleanup_reproducible_temporary_files']:steps.append(('cleanup',cleanup.run))
            steps.append(('report',report.run))
            for name,function in steps:
                marker=folder/'completed'/f'{name}.json'
                if marker.exists():continue
                state(folder,name);function(folder);save(marker,{'status':'complete','sources':sources(),'updated':time.time()})
            state(folder,'complete',1,1,status='complete')
            return read(folder/'handoff.json')
        except BaseException as error:
            import traceback
            save(folder/'failure.json',{'error':repr(error),'traceback':traceback.format_exc(),'updated':time.time()});state(folder,'needs_attention',status='needs_attention',error=repr(error));raise


def start():
    import psutil
    from ocr.paddle_suite_state import model_lock
    folder=root()
    with model_lock(folder/'launch'):
        if (folder/'handoff.json').exists():return {'status':'complete','folder':str(folder)}
        p=folder/'process.json'
        if p.exists():
            old=read(p)
            try:
                proc=psutil.Process(old['pid'])
                if abs(proc.create_time()-old['create_time'])<.01 and 'scripts.paper_release.runner' in proc.cmdline():return old
            except psutil.NoSuchProcess:pass
        with (folder/'release.log').open('ab') as log:
            proc=subprocess.Popen([str(ROOT/'.venv-benchmark/Scripts/python.exe'),'-u','-B','-m','scripts.paper_release.runner','run'],cwd=ROOT,
                stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS)
        value={'pid':proc.pid,'create_time':psutil.Process(proc.pid).create_time(),'folder':str(folder)};save(p,value);return value


def comparison():
    folder=root();path=folder/'seven_models.md'
    if (folder/'handoff.json').exists() and path.exists():return path.read_text(encoding='utf-8')
    p=folder/'state.json'
    if p.exists():
        value=read(p);return f"Đang thực hiện: {value['phase']} | {value.get('model','')} | {value['progress_percent']:.2f}% của bước hiện tại. Bảng chỉ bàn giao khi toàn bộ các bước đã hoàn tất."
    return 'Chưa khởi động đợt hậu kiểm khoa học.'


def notebook_run(resume=True):
    start();monitor()
    folder=root();return read(folder/'handoff.json') if (folder/'handoff.json').exists() else None


def quantization_table():
    final=root()/'quantization_test_results.json'
    if final.exists():
        report=read(final);base=report['FP32'];text='| Biến thể | ACC test (%) | CER test (%) | Speed ± SD (ms/ảnh) | FPS | Val gate |\n|---|---:|---:|---:|---:|---|\n'
        text+=f"| VietLPR đã chọn FP32 | {base['ACC']:.4f} | {base['CER']:.4f} | {base['Speed']:.3f} ± {base['Speed_std']:.3f} | {base['FPS']:.2f} | Chuẩn |\n"
        for value in report['results']:
            text+=f"| {value['variant']} | {value['ACC']:.4f} | {value['CER']:.4f} | {value['Speed']:.3f} ± {value['Speed_std']:.3f} | {value['FPS']:.2f} | {value['validation_quality_gate']} |\n"
        return text+'\nINT4 chỉ lượng tử hóa trọng số MatMul đủ điều kiện trong REC; DET và các toán tử khác giữ FP32. Các bản INT8 cũng có toán tử FP32 còn lại. Cùng protocol CPU năm vòng; lựa chọn và ngưỡng chất lượng đã khóa bằng validation.'
    path=root()/'quantization_report.json'
    if not path.exists():return comparison()
    report=read(path);text='| Biến thể | ACC val (%) | CER val (%) | ms/ảnh val | Đạt ngưỡng chất lượng |\n|---|---:|---:|---:|---|\n'
    base=report['fp32_validation'];text+=f"| VietLPR đã chọn FP32 | {base['scores']['ACC']:.4f} | {base['scores']['CER']:.4f} | {base['mean_ms']:.3f} | Chuẩn |\n"
    for trial in report['trials']:
        if trial['status']!='complete':text+=f"| {trial['variant']} | — | — | — | Không hỗ trợ hoặc bị loại; xem báo cáo |\n";continue
        value=trial['assessment'];text+=f"| {trial['variant']} | {value['scores']['ACC']:.4f} | {value['scores']['CER']:.4f} | {value['mean_ms']:.3f} | {trial['quality_gate']} |\n"
    return text+'\nINT4 là lượng tử hóa weight-only MatMul hợp lệ trong REC; DET và các toán tử còn lại giữ FP32. Số liệu này dùng validation, không thay bảng chính FP32.'


def monitor():
    from IPython.display import display,HTML
    import html
    handle=display(HTML('Đang đọc tiến độ…'),display_id=True)
    try:
        while True:
            folder=root();p=folder/'state.json';value=read(p) if p.exists() else {'status':'starting'}
            percent=value.get('model_progress_percent',value.get('progress_percent',0));label='model' if 'model_progress_percent' in value else 'bước'
            title=f"{value.get('model','')} · {value.get('phase','')} · {label}: {percent:.2f}% · toàn bước: {value.get('progress_percent',0):.2f}%"
            handle.update(HTML('<b>'+html.escape(title)+'</b><pre>'+html.escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre>'))
            if value.get('status') in ['complete','needs_attention']:break
            time.sleep(3)
    except KeyboardInterrupt:print('Đã dừng màn hình theo dõi; tiến trình nền tiếp tục chạy.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','run','status']);args=parser.parse_args()
    if args.action=='start':print(json.dumps(start()))
    elif args.action=='status':print(comparison())
    else:run()
