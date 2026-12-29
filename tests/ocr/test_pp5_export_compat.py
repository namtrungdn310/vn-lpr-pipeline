import copy
import unittest
import numpy as np
import onnx
import onnxruntime as ort

from scripts.pp5_export_compat import preserve_batchnorm_shape


class PP5ExportTests(unittest.TestCase):
    def model(self):
        rng=np.random.default_rng(42)
        tensors=[onnx.numpy_helper.from_array(x,name=n) for n,x in [
            ('weights',rng.normal(size=(3,2,1,1)).astype(np.float32)),('scale',np.float32([.4,1.2,.8])),
            ('bias',np.float32([.1,-.3,.2])),('mean',np.float32([.2,-.1,.6])),('var',np.float32([.4,.7,1.3]))]]
        nodes=[onnx.helper.make_node('Conv',['x','weights'],['conv']),
            onnx.helper.make_node('BatchNormalization',['conv','scale','bias','mean','var'],['y'],name='bn',epsilon=1e-5)]
        graph=onnx.helper.make_graph(nodes,'conv_bn',[onnx.helper.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[None,2,None,None])],
            [onnx.helper.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[None,3,None,None])],tensors)
        model=onnx.helper.make_model(graph,opset_imports=[onnx.helper.make_opsetid('',17)]);model.ir_version=9;return model

    def test_dynamic_shape_and_values_match_original_unfused_bn(self):
        original=self.model();modified=copy.deepcopy(original);self.assertEqual(preserve_batchnorm_shape(modified),['bn'])
        opts=ort.SessionOptions();opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        before=ort.InferenceSession(original.SerializeToString(),opts,providers=['CPUExecutionProvider'])
        after=ort.InferenceSession(modified.SerializeToString(),providers=['CPUExecutionProvider'])
        for shape in [(1,2,7,11),(2,2,3,19),(1,2,1,1)]:
            x=np.random.default_rng(17).normal(size=shape).astype(np.float32)
            np.testing.assert_allclose(after.run(None,{'x':x})[0],before.run(None,{'x':x})[0],rtol=1e-5,atol=1e-6)

    def test_weights_output_interface_and_idempotence_are_preserved(self):
        model=self.model();weights=[t.SerializeToString() for t in model.graph.initializer]
        outputs=[t.SerializeToString() for t in model.graph.output];preserve_batchnorm_shape(model)
        self.assertEqual(weights,[t.SerializeToString() for t in model.graph.initializer]);self.assertEqual(outputs,[t.SerializeToString() for t in model.graph.output])
        self.assertEqual(sum(n.op_type=='BatchNormalization' for n in model.graph.node),1)
        frozen=model.SerializeToString();self.assertEqual(preserve_batchnorm_shape(model),[]);self.assertEqual(model.SerializeToString(),frozen)

    def test_unrelated_graph_is_untouched(self):
        model=self.model();model.graph.node[1].op_type='Identity';del model.graph.node[1].input[1:];del model.graph.node[1].attribute[:]
        frozen=model.SerializeToString();self.assertEqual(preserve_batchnorm_shape(model),[]);self.assertEqual(model.SerializeToString(),frozen)


if __name__=='__main__':unittest.main()
