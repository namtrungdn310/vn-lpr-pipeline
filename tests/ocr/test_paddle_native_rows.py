import ast
import copy
from pathlib import Path
import unittest

import numpy as np

from scripts.paddle_native_rows_runtime import filter_native_quads,configure_rec_input


class NativeQuadTests(unittest.TestCase):
    def test_filter_matches_the_pinned_upstream_implementation(self):
        path=Path(__file__).resolve().parents[2]/'third_party/PaddleOCR_training/tools/infer/predict_det.py'
        if not (path.parents[2]).is_dir():
            self.skipTest("Optional PaddleOCR training checkout is absent")
        tree=ast.parse(path.read_text(encoding='utf-8'))
        owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='TextDetector')
        names={'order_points_clockwise','clip_det_res','filter_tag_det_res'}
        methods=[copy.deepcopy(n) for n in owner.body if isinstance(n,ast.FunctionDef) and n.name in names]
        module=ast.Module(body=[ast.ClassDef(name='PinnedDetector',bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
        scope={'np':np};exec(compile(ast.fix_missing_locations(module),str(path),'exec'),scope)
        detector=scope['PinnedDetector']();rng=np.random.default_rng(42);boxes=[]
        for _ in range(80):
            x,y=rng.integers(-10,90,size=2);w,h=rng.integers(0,30,size=2)
            box=np.float32([[x,y],[x+w,y],[x+w,y+h],[x,y+h]]);rng.shuffle(box);boxes.append(box)
        expected=detector.filter_tag_det_res(np.asarray(boxes).copy(),(90,100,3))
        actual=filter_native_quads(boxes,(90,100,3));np.testing.assert_array_equal(actual,expected)

    def test_original_pixel_slivers_are_rejected_before_recognition(self):
        boxes=np.float32([[[1,1],[3,1],[3,20],[1,20]],[[10,10],[40,10],[40,30],[10,30]]])
        result=filter_native_quads(boxes,(50,60,3));self.assertEqual(result.shape,(1,4,2));np.testing.assert_array_equal(result[0],boxes[1])

    def test_fixed_native_rec_input_has_expected_padding_and_float_range(self):
        class Resize:rec_image_shape=(3,48,320)
        class Pre:rec_resize=Resize()
        pre=Pre();configure_rec_input(pre,'native_eval_fixed')
        output=pre.rec_input(np.zeros((40,20,3),np.uint8))
        self.assertEqual(output.shape,(1,3,48,320));self.assertEqual(output.dtype,np.float32)
        np.testing.assert_array_equal(output[:,:,:,:24],-1.);np.testing.assert_array_equal(output[:,:,:,24:],0.)
        self.assertTrue(output.flags.c_contiguous)


if __name__=='__main__':unittest.main()
