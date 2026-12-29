"""Scientific failure modes: duplicate detections, low-IoU matching and spurious text."""
import unittest
from scripts.detection_paper.metrics import aabb_quad, average_precision, operating, text_scores, iou, envelope


class DetectorPaperTests(unittest.TestCase):
    def setUp(self):
        self.q = aabb_quad([0, 0, 10, 10])

    def test_ap_perfect_and_missing_ground_truth(self):
        p = {'quad': self.q, 'confidence': .9}
        perfect = average_precision([{'gt': [self.q], 'predictions': [p]}])
        self.assertEqual(perfect['AP50_95'], 100.)
        missing = average_precision([{'gt': [self.q, aabb_quad([20, 0, 30, 10])], 'predictions': [p]}])
        self.assertAlmostEqual(missing['AP50'], 100 * 51 / 101)

    def test_high_confidence_false_positive_penalizes_ap(self):
        rows = [{'gt': [self.q], 'predictions': [
            {'quad': aabb_quad([20, 0, 30, 10]), 'confidence': .99},
            {'quad': self.q, 'confidence': .9}]}]
        self.assertEqual(average_precision(rows)['AP50'], 50.)

    def test_two_predictions_never_match_one_gt_twice(self):
        pred = [{'quad': self.q, 'confidence': .9}, {'quad': self.q, 'confidence': .8}]
        scores = operating([{'gt': [self.q], 'predictions': pred}])
        self.assertEqual((scores['TP'], scores['FP'], scores['FN']), (1, 1, 0))

    def test_geometry_matching_cannot_pick_correct_text(self):
        scores = text_scores([{'plates': [{'quad': self.q, 'text': '30A12345'}],
            'predictions': [{'quad': self.q, 'text': 'WRONG'},
                {'quad': aabb_quad([20, 0, 30, 10]), 'text': '30A12345'}]}])
        self.assertEqual(scores['correct'], 0)
        self.assertGreater(scores['CER'], 100.)

    def test_missing_plate_counts_full_deletion(self):
        scores = text_scores([{'plates': [{'quad': self.q, 'text': '30A12345'}], 'predictions': []}])
        self.assertEqual((scores['ACC'], scores['CER'], scores['FN']), (0., 100., 1))

    def test_rotated_polygon_and_aabb_have_different_iou(self):
        diamond = [[5, 0], [10, 5], [5, 10], [0, 5]]
        self.assertAlmostEqual(iou(diamond, self.q), .5)
        self.assertEqual(iou(envelope(diamond), self.q), 1.)

    def test_polygon_iou_agrees_with_independent_shapely_geometry(self):
        from shapely.geometry import Polygon
        import cv2
        import numpy as np
        rng = np.random.default_rng(42)
        for _ in range(100):
            def rectangle():
                return cv2.boxPoints(((float(rng.uniform(0, 20)), float(rng.uniform(0, 20))),
                    (float(rng.uniform(1, 15)), float(rng.uniform(1, 15))), float(rng.uniform(-90, 90))))
            a, b = rectangle(), rectangle(); pa, pb = Polygon(a), Polygon(b)
            self.assertAlmostEqual(iou(a, b), pa.intersection(pb).area / pa.union(pb).area, places=5)

    def test_empty_prediction_does_not_produce_nan_or_high_ap(self):
        result = average_precision([{'gt': [self.q], 'predictions': []}])
        self.assertEqual((result['AP50'], result['AP50_95']), (0., 0.))

    def test_operating_confidence_does_not_filter_ap_curve(self):
        rows = [{'gt': [self.q], 'predictions': [{'quad': self.q, 'confidence': .01}]}]
        self.assertEqual(average_precision(rows)['AP50'], 100.)
        self.assertEqual(operating(rows)['Recall'], 0.)


if __name__ == '__main__':
    unittest.main()
