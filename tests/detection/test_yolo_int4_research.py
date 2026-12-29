"""Real packing, protected head and validation-only quality/compression selection."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort

from scripts.yolo_int4_research import rewrite_scoped, quantize_scoped, module_number, choose


def graph(path):
    rng = np.random.default_rng(42)
    body = rng.normal(0, .1, (2, 2, 1, 1)).astype(np.float32)
    head = rng.normal(0, .1, (3, 2, 1, 1)).astype(np.float32)
    nodes = [helper.make_node('Conv', ['x', 'body'], ['features'], name='/model.0/cv/conv/Conv', kernel_shape=[1, 1]),
        helper.make_node('Conv', ['features', 'head'], ['prediction'], name='/model.23/cv/conv/Conv', kernel_shape=[1, 1]),
        helper.make_node('MatMul', ['prediction', 'post'], ['y'], name='/model.23/constant/MatMul')]
    model = helper.make_model(helper.make_graph(nodes, 'protected_head',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2, 8, 8])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3, 8, 8])],
        [numpy_helper.from_array(body, 'body'), numpy_helper.from_array(head, 'head'),
            numpy_helper.from_array(np.eye(8, dtype=np.float32), 'post')]),
        opset_imports=[helper.make_opsetid('', 17)], ir_version=9)
    onnx.save(model, path)


def infer(path, tensor):
    options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    return session.run(None, {'x': tensor})[0]


class ProtectedInt4Tests(unittest.TestCase):
    def test_scoped_rewrite_is_exact_and_head_stays_conv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); graph(root / 'source.onnx')
            converted = rewrite_scoped(root / 'source.onnx', root / 'rewrite.onnx', 10)
            self.assertEqual(len(converted), 1)
            self.assertEqual(converted[0]['module'], 0)
            nodes = onnx.load(root / 'rewrite.onnx').graph.node
            self.assertTrue(any(n.op_type == 'Conv' and n.name == '/model.23/cv/conv/Conv' for n in nodes))
            pixels = np.random.default_rng(10).normal(size=(1, 2, 8, 8)).astype(np.float32)
            np.testing.assert_allclose(infer(root / 'source.onnx', pixels), infer(root / 'rewrite.onnx', pixels), atol=1e-6, rtol=1e-6)

    def test_genuine_int4_does_not_quantize_unlisted_constant_matmul(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); graph(root / 'source.onnx')
            converted = rewrite_scoped(root / 'source.onnx', root / 'rewrite.onnx', 22)
            receipt = quantize_scoped(root / 'rewrite.onnx', root / 'quant.onnx', converted, 32)
            self.assertEqual(receipt['MatMulNBits'], 1)
            self.assertIn('/model.23/constant/MatMul', receipt['excluded_matmuls'])
            q = onnx.load(root / 'quant.onnx')
            self.assertTrue(any(n.name == '/model.23/constant/MatMul' and n.op_type == 'MatMul' for n in q.graph.node))
            self.assertEqual(next(w for w in q.graph.initializer if w.name == 'head').data_type, TensorProto.FLOAT)
            pixels = np.ones((1, 2, 8, 8), np.float32)
            self.assertTrue(np.isfinite(infer(root / 'quant.onnx', pixels)).all())

    def test_bad_recall_rejected_even_if_file_is_smallest(self):
        baseline = {'AP': {'AP50_95': 65.}, 'operating': {'Recall': 97.}}
        good = {'name': 'qualified', 'graph': {'bytes': 800}, 'validation': {'AP': {'AP50_95': 64.5}, 'operating': {'Recall': 96.5}}}
        bad = {'name': 'small_bad', 'graph': {'bytes': 100}, 'validation': {'AP': {'AP50_95': 64.5}, 'operating': {'Recall': 86.5}}}
        self.assertIs(choose([bad, good], baseline), good)
        self.assertIsNone(choose([bad], baseline))

    def test_no_module_prefix_is_not_silently_backbone(self):
        self.assertIsNone(module_number('unknown.0/Conv'))
        self.assertEqual(module_number('/model.23/cv2/Conv'), 23)


if __name__ == '__main__':
    unittest.main()
