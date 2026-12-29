import copy
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from scripts.paddle_export_compat import lower_spatial_means


class ExportCompatTests(unittest.TestCase):
    def model(self,axes=(2,3),keepdims=1,rank=4):
        shape=[None,3,None,None] if rank==4 else [None,3,None]
        x=onnx.helper.make_tensor_value_info('x',onnx.TensorProto.FLOAT,shape)
        output_rank=rank if keepdims else rank-len(axes)
        y=onnx.helper.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[None]*output_rank)
        node=onnx.helper.make_node('ReduceMean',['x'],['y'],name='mean',axes=list(axes),keepdims=keepdims)
        model=onnx.helper.make_model(onnx.helper.make_graph([node],'spatial_mean',[x],[y]),opset_imports=[onnx.helper.make_opsetid('',17)])
        model.ir_version=9
        return model

    def test_equivalent_for_dynamic_shapes_multiple_batches_and_negative_axes(self):
        rng=np.random.default_rng(42)
        for axes in [(2,3),(-2,-1),(3,2)]:
            model=self.model(axes);before=model.SerializeToString()
            self.assertEqual(lower_spatial_means(model),['mean'])
            self.assertEqual(model.graph.node[0].op_type,'GlobalAveragePool')
            original=ort.InferenceSession(before,providers=['CPUExecutionProvider'])
            repaired=ort.InferenceSession(model.SerializeToString(),providers=['CPUExecutionProvider'])
            for shape in [(1,3,7,11),(2,3,17,513),(1,3,1,1)]:
                x=rng.normal(size=shape).astype(np.float32)
                expected=x.mean(axis=(2,3),keepdims=True)
                np.testing.assert_allclose(repaired.run(None,{'x':x})[0],expected,rtol=1e-5,atol=1e-6)
                np.testing.assert_allclose(repaired.run(None,{'x':x})[0],original.run(None,{'x':x})[0],rtol=1e-5,atol=1e-6)

    def test_channel_reductions_non_keepdims_and_rank_three_are_preserved(self):
        for model in [self.model((1,2)),self.model(keepdims=0),self.model((1,2),rank=3)]:
            before=model.SerializeToString();self.assertEqual(lower_spatial_means(model),[]);self.assertEqual(model.SerializeToString(),before)

    def test_repair_is_idempotent_and_does_not_modify_initializers(self):
        model=self.model();weight=onnx.numpy_helper.from_array(np.float32([1.,2.,3.]),name='unused_weight')
        model.graph.initializer.append(weight);weights=[t.SerializeToString() for t in model.graph.initializer]
        self.assertEqual(lower_spatial_means(model),['mean']);after=model.SerializeToString()
        self.assertEqual(lower_spatial_means(model),[]);self.assertEqual(model.SerializeToString(),after)
        self.assertEqual([t.SerializeToString() for t in model.graph.initializer],weights)


if __name__=='__main__':unittest.main()
