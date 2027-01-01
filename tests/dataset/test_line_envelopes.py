"""Kiểm tra độ phủ nét chữ của từng dòng biển số."""

import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from dataset_preparation.line_envelopes import propose_line


class LineEnvelopeTests(unittest.TestCase):
    def scene(self, missing_last=False):
        image = Image.new("RGB", (90, 115), (220, 220, 220))
        draw = ImageDraw.Draw(image)
        for x in (15, 30, 45, 60):
            draw.rectangle((x, 12, x + 9, 49), fill=(35, 35, 35))
        ink = []
        for index, x in enumerate((15, 30, 45, 60)[: 3 if missing_last else 4]):
            top = 60 + index
            draw.rectangle((x, top, x + 10, 98), fill=(35, 35, 35))
            ink.extend((xx, yy) for yy in range(top, 99) for xx in range(x, x + 11))
        return image, ink

    def test_native_algorithm_fixes_protruding_corner_and_keeps_all_ink(self):
        image, ink = self.scene()
        result = propose_line(
            np.asarray(image),
            [[9, 48], [73, 64], [75, 104], [15, 99]],
            [[[12, 10], [74, 12], [74, 52], [12, 52]]],
            "7976",
        )
        self.assertEqual(result["status"], "supported")
        quad = np.asarray(result["points"], np.float32)
        self.assertGreater(quad[0, 1], 56)
        self.assertTrue(
            all(cv2.pointPolygonTest(quad, (float(x), float(y)), True) >= -0.5 for x, y in ink)
        )

    def test_missing_character_does_not_count_as_complete_support(self):
        image, _ = self.scene(missing_last=True)
        result = propose_line(
            np.asarray(image),
            [[9, 48], [73, 64], [75, 104], [15, 99]],
            [[[12, 10], [74, 12], [74, 52], [12, 52]]],
            "7976",
        )
        self.assertEqual(result["status"], "uncertain")
