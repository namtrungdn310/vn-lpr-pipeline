import tempfile
from pathlib import Path
import unittest
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto
import onnxruntime as ort
from scripts.yolo_capacity_quantization import rewrite


class ScopeTests(unittest.TestCase):
    def test_only_selected_neck_is_rewritten_and_algebra_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);nodes=[];weights=[]
            for index,module in enumerate([0,16,23]):
                a='x' if index==0 else f'y{index-1}';b=f'y{index}'
                nodes.append(helper.make_node('Conv',[a,f'w{index}',f'b{index}'],[b],name=f'/model.{module}/conv'))
                rng=np.random.default_rng(index);weights.extend([numpy_helper.from_array(rng.normal(size=(3,3,1,1)).astype(np.float32),f'w{index}'),numpy_helper.from_array(rng.normal(size=3).astype(np.float32),f'b{index}')])
            graph=helper.make_graph(nodes,'test',[helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,3,5,5])],[helper.make_tensor_value_info('y2',TensorProto.FLOAT,[1,3,5,5])],weights)
            model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)]);model.ir_version=9;onnx.save(model,p/'a.onnx')
            converted=rewrite(p/'a.onnx',p/'b.onnx',11,22);self.assertEqual([x['module'] for x in converted],[16])
            modified=onnx.load(p/'b.onnx');convs=[n.name for n in modified.graph.node if n.op_type=='Conv']
            self.assertEqual(convs,['/model.0/conv','/model.23/conv'])
            opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
            a=ort.InferenceSession(str(p/'a.onnx'),opts,providers=['CPUExecutionProvider']);b=ort.InferenceSession(str(p/'b.onnx'),opts,providers=['CPUExecutionProvider'])
            x=np.random.default_rng(9).normal(size=(1,3,5,5)).astype(np.float32)
            np.testing.assert_allclose(a.run(None,{'x':x})[0],b.run(None,{'x':x})[0],rtol=1e-5,atol=1e-5)


if __name__=='__main__':unittest.main()
