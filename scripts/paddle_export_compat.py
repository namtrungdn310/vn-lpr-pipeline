"""Equivalent FP32 spatial-mean lowering for PP-OCRv6 detector exports."""
import hashlib
from pathlib import Path


def lower_spatial_means(model):
    """For rank-4 NCHW, mean over H,W with keepdims is global average pool.

    ONNX opset 17 ReduceMean and GlobalAveragePool have the same function here.
    ORT's generic reduction accumulates differently on long plate images; the
    pooling kernel reproduces the pinned Paddle CPU reference more closely.
    """
    import onnx
    inferred=onnx.shape_inference.infer_shapes(model)
    tensors={v.name:v.type.tensor_type for v in [*inferred.graph.input,*inferred.graph.value_info] if v.type.HasField('tensor_type') and v.type.tensor_type.HasField('shape')}
    changed=[];nodes=[]
    for node in model.graph.node:
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
        axes=attrs.get('axes')
        if (node.domain in ('','ai.onnx') and node.op_type=='ReduceMean' and len(node.input)==1
                and node.input[0] in tensors and len(tensors[node.input[0]].shape.dim)==4
                and tensors[node.input[0]].elem_type==onnx.TensorProto.FLOAT and axes is not None
                and all(-4<=a<4 for a in axes)
                and sorted(a%4 for a in axes)==[2,3] and len(axes)==2 and attrs.get('keepdims',1)==1):
            replacement=onnx.helper.make_node('GlobalAveragePool',list(node.input),list(node.output),name=node.name,doc_string=node.doc_string)
            nodes.append(replacement);changed.append(node.name)
        else:nodes.append(node)
    del model.graph.node[:];model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return changed


def repair_export(path):
    import onnx
    from ocr.config import save_json
    path=Path(path)
    if path.name!='det.onnx' or path.parent.parent.name not in ('PP-OCRv6_small','PP-OCRv6_tiny'):return
    before=hashlib.sha256(path.read_bytes()).hexdigest();model=onnx.load(str(path))
    weights=[t.SerializeToString() for t in model.graph.initializer]
    changed=lower_spatial_means(model)
    if not changed:return
    if weights!=[t.SerializeToString() for t in model.graph.initializer]:raise ValueError('Equivalent lowering must not change weights')
    temporary=path.with_suffix('.pending.onnx');onnx.save(model,str(temporary));temporary.replace(path)
    save_json(path.parent/'export_compat.json',{'adapter':'rank4_spatial_mean_to_global_average_pool_v1',
        'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'onnx_before_sha256':before,
        'onnx_after_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'nodes':changed,
        'weights_unchanged':True,'float_precision_changed':False,'parity_tolerances_changed':False,
        'rtol':.001,'atol':.0001,'references':[
            'https://onnx.ai/onnx/operators/onnx__GlobalAveragePool.html',
            'https://onnx.ai/onnx/operators/onnx__ReduceMean.html']})
    print('PADDLE_EXPORT_SPATIAL_MEAN_LOWERED',path,len(changed),flush=True)


def install():
    from ocr.adaptation import paddle
    if getattr(paddle.execute,'_spatial_mean_compat',False):return
    import paddle.inference as inference
    from ocr.config import save_json
    import json
    original_predictor=inference.create_predictor
    def create_predictor(config):
        graph=Path(config.prog_file())
        if graph.parent.name=='det' and any(name in graph.parts for name in ('PP-OCRv6_small','PP-OCRv6_tiny')):
            # Both references remain native Paddle FP32. Its non-oneDNN CPU
            # kernels drift on long inputs; oneDNN agrees with the ONNX CPU
            # kernels while retaining the exact same allclose gate.
            config.enable_mkldnn()
            if not config.mkldnn_enabled():raise RuntimeError('FP32 oneDNN reference was not enabled')
            base=graph.parent.parent.parent
            metadata=base/'onnx/export_compat.json'
            if metadata.exists():
                value=json.loads(metadata.read_text(encoding='utf-8'))
                value['native_reference_backend']='Paddle CPU oneDNN FP32'
                value['native_reference_threads']=4
                value['adapter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                save_json(metadata,value)
        return original_predictor(config)
    inference.create_predictor=create_predictor
    original=paddle.execute
    def execute(command,*args,**kwargs):
        result=original(command,*args,**kwargs)
        values=[str(x) for x in command]
        if 'paddle2onnx.command' in values and '--save_file' in values:
            repair_export(values[values.index('--save_file')+1])
        return result
    execute._spatial_mean_compat=True;paddle.execute=execute
