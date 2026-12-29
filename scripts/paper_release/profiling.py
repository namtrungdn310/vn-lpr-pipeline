"""Separate instrumentation from timing and keep the baseline model unchanged."""
from collections import defaultdict
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import numpy as np

from .common import ROOT,read,save,sha,state,memory,config,pipeline,cpu


def target(infer):
    return infer.native if hasattr(infer,'native') else infer.inner if hasattr(infer,'inner') else infer


def run(folder):
    import gc,json,onnx,onnxruntime as ort
    from ocr.data import read_split,image
    cfg=config();cpu();models=read(folder/'B0/manifest.json')['models'];rows=read_split(ROOT/cfg['dataset'],'val','det')
    # A fixed deterministic spread by original aspect ratio avoids a wide-only
    # speed probe. It is never sampled from test or model correctness.
    ordered=sorted(range(len(rows)),key=lambda i:image(rows[i]['path']).shape[1]/image(rows[i]['path']).shape[0])
    indices=[ordered[int(x)] for x in np.linspace(0,len(ordered)-1,min(cfg['profile_samples'],len(rows)))];pixels=[image(rows[i]['path']) for i in indices]
    save(folder/'profiling/selection.json',{'split':'val','indices':indices,'seed':cfg['seed'],'sampling':'deterministic aspect-ratio quantiles','test_used':False})
    summaries={}
    for model,spec in models.items():
        out=folder/'profiling'/model;out.mkdir(parents=True,exist_ok=True)
        if (out/'result.json').exists():summaries[model]=read(out/'result.json');continue
        memory(folder);state(folder,'profiling',0,len(pixels),model=model);parts=defaultdict(list);shapes=[]
        # Proxy run calls attribute DET/REC/model time while preserving output.
        class Proxy:
            def __init__(self,engine,label):self.engine=engine;self.label=label
            def __getattr__(self,name):return getattr(self.engine,name)
            def run(self,*args,**kwargs):
                feed=args[1] if len(args)>1 else kwargs.get('input_feed',{})
                shapes.append({'part':self.label,'shapes':{k:list(v.shape) for k,v in feed.items()}})
                begin=time.perf_counter_ns();value=self.engine.run(*args,**kwargs);parts[self.label].append((time.perf_counter_ns()-begin)/1e6);return value
        original_session=ort.InferenceSession
        def instrumented_session(path,*args,**kwargs):
            label=Path(str(path)).stem+'_network'
            return Proxy(original_session(path,*args,**kwargs),label)
        with patch.object(ort,'InferenceSession',side_effect=instrumented_session):infer=pipeline(spec,4)
        instrumented=True
        totals=[];calls=[]
        for i,pix in enumerate(pixels):
            counts={k:len(v) for k,v in parts.items()};begin=time.perf_counter_ns();infer(pix);totals.append((time.perf_counter_ns()-begin)/1e6)
            calls.append({k:len(v)-counts.get(k,0) for k,v in parts.items()})
            if i%8==0:state(folder,'profiling',i,len(pixels),model=model)
        # Timed production calls are entirely uninstrumented.
        del infer;gc.collect();infer=pipeline(spec,4)
        for _ in range(cfg['warmup']):infer(pixels[0])
        rounds=[]
        for repeat in range(cfg['profile_rounds']):
            times=[]
            for i in random.Random(cfg['seed']+repeat).sample(range(len(pixels)),len(pixels)):
                begin=time.perf_counter_ns();infer(pixels[i]);times.append((time.perf_counter_ns()-begin)/1e6)
            rounds.append(statistics.mean(times))
        graphs=[];operators={}
        for file in sorted((Path(spec['directory'])/'onnx').glob('*.onnx')):
            value=onnx.load(str(file),load_external_data=False)
            def dims(x):return [d.dim_value or d.dim_param for d in x.type.tensor_type.shape.dim]
            initializers=sum(int(np.prod(t.dims)) for t in value.graph.initializer)
            constants=sum(int(np.prod(a.t.dims)) for n in value.graph.node if n.op_type=='Constant' for a in n.attribute if a.name=='value' and a.HasField('t'))
            graphs.append({'graph':file.name,'inputs':[dims(x) for x in value.graph.input],'outputs':[dims(x) for x in value.graph.output],
                'initializer_elements':initializers,'constant_tensor_elements':constants,'bytes':file.stat().st_size,
                'parameter_count_note':'Stored ONNX tensor elements are not an audited count of trainable parameters. Paddle exports may store weights in Constant nodes rather than initializers.'})
            # Actual ORT operator profiling uses a separate short session and
            # matching captured validation inputs (never folded into latency).
            options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1;options.enable_profiling=True;options.profile_file_prefix=str(out/file.stem)
            options.add_session_config_entry('session.intra_op.allow_spinning','0')
            if model=='CCT_S_VN':
                from ocr.adaptation.preprocessing import cct_input
                engine=ort.InferenceSession(str(file),options,providers=['CPUExecutionProvider'])
                for pix in pixels[:8]:engine.run(None,{engine.get_inputs()[0].name:cct_input(pix)})
                profile_path=Path(engine.end_profiling());events=read(profile_path);cost=defaultdict(float)
                for event in events:
                    if event.get('cat')=='Node' and 'kernel_time' in event.get('name',''):cost[event.get('args',{}).get('op_name','unknown')]+=event.get('dur',0)/1000
                operators[file.name]=dict(sorted(cost.items(),key=lambda x:-x[1]));del engine
            del value
        report={'model':model,'split':'val','test_used':False,'graphs':graphs,'input_shapes_observed':shapes,
            'instrumentation_supported':instrumented,'instrumented_total_mean_ms':statistics.mean(totals),
            'network_total_ms':{k:sum(v) for k,v in parts.items()},'network_call_counts':calls,
            'uninstrumented_round_mean_ms':rounds,'uninstrumented_mean_ms':statistics.mean(rounds),
            'instrumented_numbers_are_not_benchmark_results':True,'operator_profile_ms':operators,
            'timing_scope':'whole crop to final string; no disk/model initialization; all row-rescue/beam costs included'}
        save(out/'result.json',report);summaries[model]=report;del infer;gc.collect()
    save(folder/'profiling_summary.json',summaries);return summaries
