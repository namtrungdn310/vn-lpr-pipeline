"""Compare CPU execution optimizations without changing models or parity tolerances."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',required=True);p.add_argument('--model',required=True);p.add_argument('--task',default='det');p.add_argument('--mkldnn',action='store_true');a=p.parse_args()
    os.environ['VN_LPR_OCR_CONFIG']=a.profile
    import cv2
    import numpy as np
    import paddle.inference as inference
    import onnxruntime as ort
    from ocr.adaptation.common import directory
    from ocr.adaptation.data import rows
    from ocr.adaptation.paddle import native_eval_resize
    from ocr.paddle_suite_runtime import Preprocessor
    from ocr.data import image
    from ocr.config import save_json
    import yaml
    import ctypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),sum(1<<i for i in [0,2,4,6])):raise ctypes.WinError()
    cv2.setNumThreads(1)
    base=directory(a.model);target=base/'source'/a.task
    graph=next(iter([*target.glob('*.json'),*target.glob('*.pdmodel')]))
    resize=native_eval_resize(yaml.safe_load((base/'det.yml').read_text(encoding='utf-8')))
    pre=Preprocessor(base,resize);dataset=rows('val',a.task)[:3]
    inputs=[pre.det_input(image(r['path']))[0] if a.task=='det' else pre.rec_input(image(r['path'])) for r in dataset]
    engines={}
    for mode,level in [('disabled',ort.GraphOptimizationLevel.ORT_DISABLE_ALL),('basic',ort.GraphOptimizationLevel.ORT_ENABLE_BASIC),('all',ort.GraphOptimizationLevel.ORT_ENABLE_ALL)]:
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1;options.graph_optimization_level=level
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        engines[mode]=ort.InferenceSession(str(base/'onnx'/f'{a.task}.onnx'),options,providers=['CPUExecutionProvider'])
    outputs={mode:[engine.run(None,{engine.get_inputs()[0].name:data})[0] for data in inputs] for mode,engine in engines.items()}
    results=[]
    for ir in ([True] if a.mkldnn else [True,False]):
        for threads in ([4] if a.mkldnn else [4,1]):
            config=inference.Config(str(graph),str(target/'inference.pdiparams'));config.disable_gpu();config.disable_mkldnn()
            if a.mkldnn:config.enable_mkldnn()
            config.switch_ir_optim(ir);config.set_cpu_math_library_num_threads(threads);config.disable_glog_info()
            predictor=inference.create_predictor(config)
            for i,data in enumerate(inputs):
                handle=predictor.get_input_handle(predictor.get_input_names()[0]);handle.reshape(data.shape);handle.copy_from_cpu(data);predictor.run()
                reference=predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
                for mode in engines:
                    actual=outputs[mode][i];diff=np.abs(actual-reference);mismatch=diff>(1e-4+1e-3*np.abs(reference))
                    record={'paddle_ir_optim':ir,'paddle_threads':threads,'ort_optim':mode,'image':dataset[i]['relative'],
                        'shape':list(data.shape),'max_abs':float(diff.max()),'mismatch_elements':int(mismatch.sum()),'elements':int(diff.size),'passed':not mismatch.any()}
                    results.append(record);print('PARITY',json.dumps(record),flush=True)
                    save_json(base/('parity_probe_mkldnn.json' if a.mkldnn else 'parity_probe.json'),results)


if __name__=='__main__':main()
