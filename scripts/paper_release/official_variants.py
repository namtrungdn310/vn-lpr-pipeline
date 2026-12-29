"""Pinned official English/Latin REC exports; no training or framework upgrade."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

from .common import ROOT,config,read,save,sha,state,memory,child


def export_probe(folder):
    import cv2,numpy as np,onnx,onnxruntime as ort,paddle.inference as native
    from ocr.data import read_split,image
    from ocr.paddle_suite_runtime import Preprocessor
    from scripts.paddle_native_rows_runtime import configure_rec_input
    cv2.setNumThreads(1);record=read(folder/'source.json');graph=folder/'onnx/rec.onnx';graph.parent.mkdir(exist_ok=True)
    command=[sys.executable,'-m','paddle2onnx.command','--model_dir',str(folder/'native'),'--model_filename','inference.json',
        '--params_filename','inference.pdiparams','--save_file',str(graph),'--opset_version','17']
    subprocess.run(command,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    onnx.checker.check_model(onnx.load(str(graph)))
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    options.add_session_config_entry('session.intra_op.allow_spinning','0')
    engine=ort.InferenceSession(str(graph),options,providers=['CPUExecutionProvider'])
    cfg=native.Config(str(folder/'native/inference.json'),str(folder/'native/inference.pdiparams'))
    cfg.disable_gpu();cfg.disable_mkldnn();cfg.set_cpu_math_library_num_threads(4);predictor=native.create_predictor(cfg)
    rows=read_split(ROOT/config()['dataset'],'val','rec')
    ordered=sorted(rows,key=lambda r:image(r['path']).shape[1]/image(r['path']).shape[0])
    chosen=[ordered[int(i)] for i in np.linspace(0,len(ordered)-1,12)]
    checks=[]
    for mode in ['dynamic','native_eval_fixed']:
        pre=Preprocessor(folder,{})
        configure_rec_input(pre,mode)
        if engine.get_outputs()[0].shape[-1]!=len(pre.decoder.character):raise ValueError('Official REC dictionary/output mismatch')
        for row in chosen:
            data=pre.rec_input(image(row['path']));handle=predictor.get_input_handle(predictor.get_input_names()[0]);handle.reshape(data.shape);handle.copy_from_cpu(data);predictor.run()
            reference=predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu();actual=engine.run(None,{engine.get_inputs()[0].name:data})[0]
            if not np.isfinite(actual).all():raise ValueError('Nonfinite official ONNX')
            np.testing.assert_allclose(actual,reference,rtol=1e-3,atol=1e-4)
            checks.append({'image':row['relative'],'mode':mode,'max_abs':float(np.max(np.abs(actual-reference)))})
    save(folder/'export_parity.json',{'status':'passed','rtol':.001,'atol':.0001,'precision':'FP32','native_backend':'Paddle CPU FP32, oneDNN disabled',
        'samples':len(chosen),'checks':checks,'rec_sha256':sha(graph),'source':record,'training_started':False})


def prepare(folder):
    variants=[];cfg=config();base=read(folder/'B0/manifest.json')['models']
    for source in cfg['official_recognition_candidates']:
        name=source['repo'].split('/')[-1];target=folder/'official_variants'/name;target.mkdir(parents=True,exist_ok=True)
        receipt=target/'export_parity.json'
        if receipt.exists() and read(receipt)['status']=='passed':variants.append({'name':name,'model':source['model'],'folder':str(target),'rec_sha256':read(receipt)['rec_sha256']});continue
        memory(folder);state(folder,'official_rec_export',model=source['model'],variant=name)
        try:
            native=target/'native';native.mkdir(exist_ok=True);files={}
            for file in ['README.md','inference.json','inference.pdiparams','inference.yml']:
                url=f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{file}"
                path=native/file
                if not path.exists():
                    temp=path.with_suffix(path.suffix+'.download')
                    with urllib.request.urlopen(url,timeout=90) as response,temp.open('wb') as out:shutil.copyfileobj(response,out)
                    temp.replace(path)
                files[file]=sha(path)
            save(target/'source.json',{**source,'files':files,'additional_training_trials':0,'status':'official inference model; no finetuning'})
            for task in ['det','rec']:
                p=target/'source'/task/'inference.yml';p.parent.mkdir(parents=True,exist_ok=True)
                origin=Path(base[source['model']]['directory'])/'onnx/det.yml' if task=='det' else native/'inference.yml'
                shutil.copy2(origin,p)
            log=target/'export.log'
            command=[str(ROOT/'.venv-paddle-export/Scripts/python.exe'),'-u','-B','-m','scripts.paper_release.official_variants','--probe',str(target)]
            code=child(command,log,timeout=900,env={'PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
            if code or not receipt.exists():raise ValueError('Strict official export/parity failed; see '+str(log))
            variants.append({'name':name,'model':source['model'],'folder':str(target),'rec_sha256':sha(target/'onnx/rec.onnx')})
        except Exception as error:save(target/'excluded.json',{'reason':repr(error),'model':source,'tolerances_not_relaxed':True})
    save(folder/'official_variants.json',variants);return variants


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--probe',type=Path,required=True);export_probe(parser.parse_args().probe)
