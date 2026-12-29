"""Two validation-only INT4 scopes protecting the original backbone and head."""
from copy import deepcopy
from pathlib import Path
from scripts.yolo_capacity_common import ROOT,folder,baseline,read,save,sha,state,validate

SPECS=[{'name':'int4_neck11_22_b32','first':11,'last':22,'block':32},
       {'name':'int4_neck19_22_b32','first':19,'last':22,'block':32}]


def rewrite(source,target,first,last):
    import onnx
    from scripts.yolo_int4_research import rewrite_scoped
    # The existing audited algebra builds candidate pointwise MatMuls. Restore
    # every Conv outside the explicit allowed scope before the graph is saved.
    intermediate=Path(target).with_suffix('.all_modules.onnx')
    converted=rewrite_scoped(source,intermediate,last)
    original=onnx.load(source);modified=onnx.load(intermediate)
    source_nodes={n.name:n for n in original.graph.node}
    excluded={r['matmul']:r for r in converted if not first<=r['module']<=last}
    output=[]
    for node in modified.graph.node:
        prefix=next((name for name in excluded if node.name==name or node.name.startswith(name+'_')),None)
        if prefix is None:output.append(deepcopy(node))
        elif node.name==prefix+'_in':output.append(deepcopy(source_nodes[excluded[prefix]['source_conv']]))
    initializers={w.name:w for w in [*original.graph.initializer,*modified.graph.initializer]}
    used={name for node in output for name in node.input}|{o.name for o in modified.graph.output}
    del modified.graph.node[:];modified.graph.node.extend(output)
    del modified.graph.initializer[:];modified.graph.initializer.extend(deepcopy(w) for name,w in initializers.items() if name in used)
    del modified.graph.value_info[:]
    onnx.checker.check_model(modified);onnx.save(modified,target)
    allowed=[r for r in converted if first<=r['module']<=last]
    if not allowed:raise ValueError('No actual pointwise weight inside selected scope')
    return allowed


def freeze():
    p=folder()/'quantization';p.mkdir(exist_ok=True)
    value={'specs':SPECS,'source_graph_sha256':sha(baseline()/'models/fp32/model.onnx'),
        'source_val_sha256':sha(baseline()/'models/fp32/val.json'),'code_sha256':sha(__file__),
        'source_rewrite_sha256':sha(ROOT/'scripts/yolo_int4_research.py'),'dataset_sha256':sha(baseline()/'dataset.json'),
        'quality_gate':'At most1pp loss in AP50-95 AND fixed-threshold recall versus same FP32; select lowest full-val latency among qualified.',
        'selection_split':'val','test_used':False}
    path=p/'plan.json'
    if path.exists() and read(path)!=value:raise ValueError('INT4 follow-up plan changed')
    save(path,value);return value


def prepare(name):
    import onnx
    from plate_detection.runtime import PlateDetector,letterbox
    from plate_detection.data import read_image
    from plate_detection.train import compare_outputs
    from scripts.yolo_int4_research import quantize_scoped
    from scripts.roboflow_paper import evaluate
    from scripts.roboflow_paper.common import cpu,memory
    cpu();memory(6);validate();freeze()
    # Keep immutable primary study status intact while reusing its evaluator.
    evaluate.state=state
    spec=next(s for s in SPECS if s['name']==name);dest=folder()/'quantization'/name;dest.mkdir(exist_ok=True)
    source=baseline()/'models/fp32/model.onnx';target=dest/'model.onnx';proof=dest/'prepared.json'
    if not proof.exists():
        state('build_protected_INT4',model=name)
        rewritten=dest/'scoped_fp32.onnx';converted=rewrite(source,rewritten,spec['first'],spec['last'])
        a=PlateDetector(source,confidence=.25);b=PlateDetector(rewritten,confidence=.25);checks=[]
        for row in [r for r in read(baseline()/'dataset.json')['rows'] if r['split']=='val'][:8]:
            x=letterbox(read_image(row['path']),640)[0]
            count,error=compare_outputs(a.engine.run(None,{a.input:x})[0],b.engine.run(None,{b.input:x})[0],.25)
            checks.append({'id':row['id'],'matched':count,'max_score_error':error})
        del a,b
        if not sum(c['matched'] for c in checks):raise ValueError('No actual object in algebra checks')
        packing=quantize_scoped(rewritten,target,converted,spec['block'])
        model=onnx.load(target)
        if any(r['module']<spec['first'] or r['module']>spec['last'] or r['module']==23 for r in converted):raise ValueError('Scope leak')
        save(proof,{'spec':spec,'source_sha256':sha(source),'graph_sha256':sha(target),'graph_bytes':target.stat().st_size,
            'converted':converted,'packing':packing,'algebra_checks':checks,'plan_sha256':sha(folder()/'quantization/plan.json'),
            'scope':f"W4A32 pointwise weights in modules{spec['first']}-{spec['last']}, block32; backbone0-10, head23 and remaining operations FP32",'test_used':False})
    else:
        value=read(proof)
        if value['graph_sha256']!=sha(target) or value['source_sha256']!=sha(source):raise ValueError('Prepared INT4 changed')
    evaluate.assess(target,'val',dest/'val.json');evaluate.val_speed(target,dest/'speed.json')


def select():
    from scripts.roboflow_paper.quantization import qualified
    base=read(baseline()/'models/fp32/val.json');rows=[]
    # Include the original failed candidate as an explicit control.
    names=[baseline()/'candidates/int4_backbone_b32']+[folder()/'quantization'/s['name'] for s in SPECS]
    for dest in names:
        val=read(dest/'val.json');speed=read(dest/'speed.json');graph=dest/'model.onnx'
        if val['protocol']['model_sha256']!=sha(graph):raise ValueError('Val graph changed')
        rows.append({'name':dest.name,'path':str(graph),'sha256':sha(graph),'AP50':val['AP']['AP50'],'AP50_95':val['AP']['AP50_95'],
            'recall':val['operating']['Recall'],'val_mean_ms':speed['mean_ms'],'bytes':graph.stat().st_size,'quality_gate':qualified(val,base)})
    eligible=[r for r in rows if r['quality_gate']]
    chosen=min(eligible,key=lambda r:(r['val_mean_ms'],-r['AP50_95'],r['bytes'])) if eligible else None
    value={'status':'complete','rows':rows,'selected':chosen,'selection_split':'val','test_used':False}
    save(folder()/'quantization/selection.json',value);return value


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','select']);parser.add_argument('name',nargs='?');a=parser.parse_args()
    if a.action=='prepare':prepare(a.name)
    else:print(select())
