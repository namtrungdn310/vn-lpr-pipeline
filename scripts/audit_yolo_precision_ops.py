"""Inspect real stored bit widths and CPU graph fusion, outside any timing pass."""
from collections import Counter
from pathlib import Path

from scripts.roboflow_paper.common import folder, read, save, sha, cpu, validate


def run():
    import onnx
    import onnxruntime as ort
    from onnx import helper, TensorProto
    validate()
    if not (folder()/'handoff.json').exists():
        raise ValueError('Inspect only after the selected table is complete')
    cpu(); selected=read(folder()/'selected_models.json'); results={}
    dest=folder()/'precision_diagnostics';dest.mkdir(exist_ok=True)
    for kind,spec in selected.items():
        source=Path(spec['path'])
        if sha(source)!=spec['sha256']:raise ValueError('Selected graph changed')
        model=onnx.load(source);onnx.checker.check_model(model)
        dtypes=Counter(TensorProto.DataType.Name(w.data_type) for w in model.graph.initializer)
        ops=Counter(n.op_type for n in model.graph.node)
        packed=[]
        for node in model.graph.node:
            if node.op_type=='MatMulNBits':
                attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
                if attrs.get('bits')!=4:raise ValueError('Reported INT4 node is not four-bit')
                packed.append({'name':node.name,'bits':attrs['bits'],'block_size':attrs.get('block_size')})
        if kind=='fp32' and (dtypes.get('FLOAT16') or ops.get('QuantizeLinear') or packed):
            raise ValueError('FP32 graph contains unexpected low-precision operators')
        if kind=='int8' and not (dtypes.get('INT8') and ops.get('QuantizeLinear') and ops.get('DequantizeLinear')):
            raise ValueError('INT8 graph is not genuinely quantized')
        if kind=='int4' and not packed:raise ValueError('INT4 graph contains no packed4-bit operator')
        optimized=dest/(kind+'_CPU_specific_diagnostic.onnx')
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL;options.log_severity_level=3
        options.optimized_model_filepath=str(optimized)
        engine=ort.InferenceSession(str(source),options,providers=['CPUExecutionProvider'])
        optimized_ops=Counter(n.op_type for n in onnx.load(optimized).graph.node)
        results[kind]={'source_sha256':sha(source),'stored_initializer_types':dict(dtypes),'stored_ops':dict(ops),
            'packed_four_bit_nodes':packed,'CPU_optimized_ops':dict(optimized_ops),
            'CPU_specific_diagnostic_sha256':sha(optimized),'diagnostic_graph_is_not_deployment_artifact':True}
        del engine
    result={'status':'passed','models':results,'code_sha256':sha(__file__),
        'inference_or_timing_performed':False,'model_selection_changed':False,'provider':'CPUExecutionProvider','onnxruntime':ort.__version__}
    save(dest/'precision_ops.json',result);return result


if __name__=='__main__':
    run()
