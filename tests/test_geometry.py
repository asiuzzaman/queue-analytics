import unittest

from queue_analytics.geometry import bottom_center, iou, nms, point_in_polygon

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
L_SHAPE = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]


class PointInPolygonTest(unittest.TestCase):
    def test_inside_square_returns_true(self):
        self.assertTrue(point_in_polygon((5, 5), SQUARE))

    def test_outside_square_returns_false(self):
        self.assertFalse(point_in_polygon((15, 5), SQUARE))

    def test_concave_notch_is_outside(self):
        self.assertFalse(point_in_polygon((7, 7), L_SHAPE))
        self.assertTrue(point_in_polygon((2, 8), L_SHAPE))


class IouTest(unittest.TestCase):
    def test_identical_boxes_return_one(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_disjoint_boxes_return_zero(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_half_overlap(self):
        # intersection 50, union 100 + 100 - 50 = 150
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)


class NmsTest(unittest.TestCase):
    def test_duplicate_box_is_suppressed(self):
        boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
        scores = [0.9, 0.8, 0.7]
        self.assertEqual(nms(boxes, scores, 0.5), [0, 2])

    def test_keeps_highest_score_first(self):
        boxes = [(0, 0, 10, 10), (1, 1, 11, 11)]
        self.assertEqual(nms(boxes, [0.3, 0.95], 0.5), [1])


class AnchorTest(unittest.TestCase):
    def test_bottom_center_is_feet(self):
        self.assertEqual(bottom_center((10, 20, 30, 100)), (20.0, 100))


if __name__ == "__main__":
    unittest.main()
