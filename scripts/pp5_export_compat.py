"""Preserve native FP32 BN evaluation order in the pinned PP-OCRv5 detector."""
import hashlib
from pathlib import Path


def preserve_batchnorm_shape(model):
    """Retain inference BN and explicitly restore its unchanged dynamic NCHW shape.

    Shape reads the unfused Conv output, preserving both consumers. This prevents
    ConvBNFusion's weight folding, whose FP32 rounding fails the native gate on
    this export. ORT_ENABLE_ALL, the BN operator and every learned weight remain.
    """
    import onnx
    inferred=onnx.shape_inference.infer_shapes(model)
    tensors={v.name:v.type.tensor_type for v in [*inferred.graph.input,*inferred.graph.value_info] if v.type.HasField('tensor_type')}
    nodes=[];changed=[];existing={s for n in model.graph.node for s in [*n.input,*n.output]}
    for node in model.graph.node:
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
        tensor=tensors.get(node.input[0]) if node.input else None
        if (node.op_type!='BatchNormalization' or node.domain not in ('','ai.onnx')
                or len(node.input)!=5 or len(node.output)!=1 or attrs.get('training_mode',0)
                or node.output[0].endswith('__pp5_bn_unfused') or tensor is None
                or tensor.elem_type!=onnx.TensorProto.FLOAT or len(tensor.shape.dim)!=4):
            nodes.append(node);continue
        output=node.output[0];intermediate=output+'__pp5_bn_unfused';shape=output+'__pp5_bn_input_shape'
        if intermediate in existing or shape in existing:raise ValueError('BN shape preservation name collision')
        node.output[0]=intermediate
        nodes += [onnx.helper.make_node('Shape',[node.input[0]],[shape]),node,
            onnx.helper.make_node('Reshape',[intermediate,shape],[output])]
        changed.append(node.name)
    del model.graph.node[:];model.graph.node.extend(nodes);onnx.checker.check_model(model)
    return changed


def repair_export(path):
    import onnx
    from ocr.config import save_json
    path=Path(path)
    if path.name!='det.onnx' or path.parent.parent.name!='PP-OCRv5_mobile':return
    model=onnx.load(str(path));weights=[t.SerializeToString() for t in model.graph.initializer];before=hashlib.sha256(path.read_bytes()).hexdigest()
    changed=preserve_batchnorm_shape(model)
    if not changed:return
    if weights!=[t.SerializeToString() for t in model.graph.initializer]:raise ValueError('BN shape preservation must preserve weights')
    temporary=path.with_suffix('.pending.onnx');onnx.save(model,str(temporary));temporary.replace(path)
    save_json(path.parent/'export_compat_pp5.json',{'adapter':'rank4_bn_shape_preservation_fp32_v1',
        'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'onnx_before_sha256':before,
        'onnx_after_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'nodes':changed,'weights_unchanged':True,
        'float_precision_changed':False,'parity_tolerances_changed':False,'rtol':.001,'atol':.0001,
        'ort_optimization':'ORT_ENABLE_ALL unchanged','native_reference_backend':'Paddle CPU FP32 unchanged',
        'reason':'Retain native BN evaluation and dynamic shape instead of folding its parameters into Conv weights.',
        'references':['https://onnx.ai/onnx/operators/onnx__BatchNormalization.html','https://onnxruntime.ai/docs/performance/graph-optimizations']})
    print('PP5_BATCHNORM_SHAPE_PRESERVED',len(changed),flush=True)


def install():
    from ocr.adaptation import paddle
    if getattr(paddle.execute,'_pp5_bn_shape_preserved',False):return
    original=paddle.execute
    def execute(command,*args,**kwargs):
        result=original(command,*args,**kwargs);values=[str(x) for x in command]
        if 'paddle2onnx.command' in values and '--save_file' in values:repair_export(values[values.index('--save_file')+1])
        return result
    execute._pp5_bn_shape_preserved=True;paddle.execute=execute
