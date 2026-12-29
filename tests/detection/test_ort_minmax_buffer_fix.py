import tempfile
from pathlib import Path
import unittest
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.calibrate import MinMaxCalibrater
from scripts.roboflow_ort_minmax_fix import collect_data


class BufferFixTest(unittest.TestCase):
    def test_streaming_matches_all_sample_minmax_with_early_extremes(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)
            graph=helper.make_graph([helper.make_node('Conv',['x','w'],['y'],name='conv')], 'tiny',
                [helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,1,2,2])],
                [helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,1,2,2])],
                [numpy_helper.from_array(np.ones((1,1,1,1),np.float32),'w')])
            model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',17)]);model.ir_version=9
            onnx.save(model,p/'source.onnx')
            class Reader(CalibrationDataReader):
                def __init__(self,n):self.items=iter([-1000.,999.]+list(range(n-2)))
                def get_next(self):
                    value=next(self.items,None)
                    return None if value is None else {'x':np.full((1,1,2,2),value,np.float32)}
            for count in [16,17]:
                ranges=[]
                for bounded in [False,True]:
                    cal=MinMaxCalibrater(p/'source.onnx',op_types_to_calibrate=['Conv'],
                        augmented_model_path=str(p/f'aug_{count}_{bounded}.onnx'),max_intermediate_outputs=4 if bounded else None)
                    cal.augment_graph();cal.create_inference_session()
                    if bounded:collect_data(cal,Reader(count))
                    else:cal.collect_data(Reader(count))
                    ranges.append(cal.compute_data())
                    if bounded:self.assertEqual(cal.complete_sample_count,count)
                self.assertEqual(set(ranges[0].keys()),set(ranges[1].keys()))
                for name in ranges[0]:
                    for a,b in zip(ranges[0][name].range_value,ranges[1][name].range_value):
                        np.testing.assert_array_equal(a,b)
                    self.assertEqual(ranges[1][name].range_value[0].item(),-1000.)
                    self.assertEqual(ranges[1][name].range_value[1].item(),999.)


if __name__=='__main__':unittest.main()
