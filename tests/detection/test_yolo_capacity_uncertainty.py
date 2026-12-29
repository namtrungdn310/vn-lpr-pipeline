import unittest
import numpy as np
from scripts.audit_yolo_capacity_uncertainty import prepare,weighted_AP
from scripts.detection_paper.metrics import average_precision


class CapacityUncertaintyTests(unittest.TestCase):
    def test_weighted_image_AP_matches_explicit_resampling(self):
        q=[[0,0],[10,0],[10,10],[0,10]];other=[[20,20],[30,20],[30,30],[20,30]]
        rows=[{'gt':[q],'predictions':[{'quad':q,'confidence':.9}]},
            {'gt':[q],'predictions':[{'quad':other,'confidence':.8}]},
            {'gt':[q],'predictions':[]}]
        weights=np.array([2,1,3]);expanded=[row for row,count in zip(rows,weights) for _ in range(count)]
        expected=average_precision(expanded)
        np.testing.assert_allclose(weighted_AP(prepare(rows),weights),[v['AP'] for v in expected['per_threshold']],rtol=0,atol=1e-10)
    def test_identical_perfect_predictions_have_zero_paired_delta(self):
        q=[[0,0],[10,0],[10,10],[0,10]]
        rows=[{'gt':[q],'predictions':[{'quad':q,'confidence':.9}]} for _ in range(4)]
        ready=prepare(rows)
        for weights in [np.array([4,0,0,0]),np.array([1,1,1,1]),np.array([0,1,1,2])]:
            np.testing.assert_array_equal(weighted_AP(ready,weights),np.full(10,100.))


if __name__=='__main__':unittest.main()
