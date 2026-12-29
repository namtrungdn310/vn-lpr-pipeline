"""Quantize the selected geometry-corrected VietLPR, calibrating on train only."""
import copy
import gc
from pathlib import Path
import random
import statistics
import time

import numpy as np

from .common import ROOT,read,save,sha,state,memory,config,pipeline,cpu


def assess(spec,rows):
    from ocr.data import image
    from ocr.metrics import text_scores
    infer=pipeline(spec,4)
    for _ in range(20):infer(image(rows[0]['path']))
    predictions=[];times=[]
    for row in rows:
        pixels=image(row['path']);begin=time.perf_counter_ns();value=infer(pixels);times.append((time.perf_counter_ns()-begin)/1e6);predictions.append(value['text'])
    return {'scores':text_scores(predictions,[r['text'] for r in rows]),'mean_ms':statistics.mean(times),
        'predictions':[{'relative':r['relative'],'reference':r['text'],'prediction':p,'time_ms':t} for r,p,t in zip(rows,predictions,times)]}


def run(folder):
    import cv2,onnx,shutil
    from ocr.data import read_split,image,split_signature
    from ocr.adaptation.quantize import make_int8,make_int4,graph_info
    cfg=config();cpu();source=read(folder/'selected_registry.json')['VietLPR_v1'];work=folder/'quantization';work.mkdir(exist_ok=True)
    val=read_split(ROOT/cfg['dataset'],'val','det');memory(folder)
    baseline=assess(source,val)
    if baseline['scores']!=source['validation_scores']:raise ValueError('Quantization baseline is not the selected VietLPR')
    infer=pipeline(source,4);native=infer.native
    rows=read_split(ROOT/cfg['dataset'],'train','det');indices=random.Random(cfg['seed']).sample(range(len(rows)),min(cfg['quantization_calibration_images'],len(rows)))
    tensor=lambda p:np.ascontiguousarray(p.astype(np.float32).transpose(2,0,1)[None]/255.)
    tensors={'det':[],'rec':[]}
    for index in indices:
        pix=image(rows[index]['path']);tensors['det'].append(tensor(cv2.resize(pix,(native.S,native.S))))
        for quad,_ in native.detect(pix):tensors['rec'].append(tensor(native.crop(pix,quad)))
    if not tensors['rec']:raise ValueError('No train REC crops for calibration')
    save(work/'calibration.json',{'split':'train','test_used':False,'indices':indices,'det_samples':len(tensors['det']),'rec_samples':len(tensors['rec']),
        'source_directory':source['directory'],'source_validation':baseline['scores'],'crop_adapter':'GeometryLPR'})
    trials=[]
    specifications=[('int8_matmul',{'method':'dynamic','ops':['MatMul']},['rec']),
        ('int8_conv_matmul',{'method':'static','ops':['Conv','MatMul'],'activation':'u8','weight':'s8'},['det','rec']),
        ('int4_weight_only',{'block':32},['rec'])]
    for name,spec,tasks in specifications:
        target=work/name;record=target/'result.json'
        if record.exists():trials.append(read(record));continue
        memory(folder);state(folder,'quantization',model='VietLPR_v1',variant=name)
        try:
            (target/'onnx').mkdir(parents=True,exist_ok=True)
            for file in (Path(source['directory'])/'onnx').iterdir():
                if file.is_file():shutil.copy2(file,target/'onnx'/file.name)
            for task in tasks:
                original=Path(source['directory'])/'onnx'/f'{task}.onnx';output=target/'onnx'/f'{task}.onnx'
                if name.startswith('int8'):make_int8(original,output,tensors[task],spec)
                else:make_int4(original,output,spec['block'])
                onnx.checker.check_model(onnx.load(str(output)))
            info={task:graph_info(target/'onnx'/f'{task}.onnx') for task in ['det','rec']}
            if not any(v['quantized'] for v in info.values()):raise ValueError('No actually quantized operators')
            variant={**source,'directory':str(target)};measured=assess(variant,val)
            passed=(measured['scores']['ACC']>=baseline['scores']['ACC']-cfg['quantization_quality_max_acc_loss_pp']
                and measured['scores']['CER']<=baseline['scores']['CER']+cfg['quantization_quality_max_cer_increase_pp'])
            result={'status':'complete','variant':name,'spec':spec,'quality_gate':passed,'assessment':measured,'graph_info':info,
                'precision_scope':'Detector remains FP32; only eligible constant MatMul weights in REC are INT4.' if name.startswith('int4') else 'Eligible selected operators only; unconverted operators remain FP32.',
                'source_directory':source['directory'],'selection_split':'val','test_used_for_selection':False,
                'files':{p.name:sha(p) for p in (target/'onnx').iterdir() if p.is_file()}}
        except Exception as error:result={'status':'excluded','variant':name,'reason':repr(error),'precision_not_falsely_relabelled':True}
        save(record,result);trials.append(result);gc.collect()
    report={'source':source,'fp32_validation':baseline,'trials':trials,'main_seven_model_table_precision':'FP32 unchanged',
        'calibration_split':'train','quality_gate_split':'val','test_used_for_selection':False,
        'deployment_recommendation':'Keep FP32 unless a genuinely quantized candidate passes quality gates and is faster under production timing.'}
    registry={}
    for trial in trials:
        if trial['status']!='complete':continue
        name=trial['variant'];target=work/name;ledger=target/'validation_ledger.json';measured=trial['assessment']
        save(ledger,{'val_signature':split_signature(val),'rows':{str(i):r for i,r in enumerate(measured['predictions'])}})
        registry[name]={**source,'directory':str(target),'validation_scores':measured['scores'],
            'release_validation_ledger':str(ledger),'release_validation_ledger_sha256':sha(ledger),
            'release_artifacts':trial['files'],'quality_gate':trial['quality_gate'],'precision_scope':trial['precision_scope']}
    save(folder/'quantization_registry.json',registry)
    save(folder/'quantization_report.json',report);return report
