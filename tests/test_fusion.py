"""Offline tests. Run python -m unittest discover -s tests."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fusion import ink_weight, combine, rank_views


def result(labels):
    boxes = [SimpleNamespace(cls=np.array(i), conf=np.array(.85),
                             xyxy=np.array([[2., 3., 12., 15.]]))
             for i in range(len(labels))]
    return SimpleNamespace(boxes=boxes, names=labels)


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((40, 60, 3), 235, np.uint8)

    def test_ink(self):
        for color, good, bad in [((25,25,25), "AS", "AD"), ((25,25,195), "AH", "AC")]:
            self.frame[:15] = color
            self.assertEqual(ink_weight(self.frame, (0,0,60,40), good), 1)
            self.assertLess(ink_weight(self.frame, (0,0,60,40), bad), 1)

    def test_empty(self):
        self.assertEqual(combine(self.frame, [], lambda *_: result([]), .5), [])

    def test_clear_views_do_not_request_crops(self):
        def unused():
            self.fail("The crop generator should not be opened")
            yield
        hits = combine(self.frame, unused(), lambda *_: result(["AS","2C"]), .5)
        self.assertEqual({h[0] for h in hits}, {"AS","2C"})

    def test_crop_only_at_low_threshold(self):
        outputs = iter([result([]), result([]), result(["QC"])])
        hits = combine(self.frame, [(self.frame, np.eye(3))], lambda *_: next(outputs), .2)
        self.assertEqual(hits[0][0], "QC")

    def test_challenger_can_replace_third_card(self):
        top = {k: (.80, None) for k in ["AS","KD","5C"]}
        direct = dict(top, QH=(.8,None))
        _, stable = rank_views(direct, top, {}, .5)
        self.assertFalse(stable)
        final, _ = rank_views(direct, top, {"QH":(.99,None)}, .5)
        self.assertEqual(final[0][0], "QH")

    def test_early_exit_matches_exhaustive_scoring(self):
        rng = np.random.default_rng(42)
        for _ in range(1000):
            def votes():
                return {k:(rng.random(),None) for k in "ABCDEF" if rng.random() < .5}
            direct, rotated = votes(), votes()
            threshold = rng.choice([.2,.3,.5,.7,.95])
            local = {}
            initial = None
            for _ in range(4):
                ranked, stable = rank_views(direct, rotated, local, threshold)
                ids = {x[0] for x in ranked}
                if initial is not None:
                    self.assertEqual(initial, ids)
                if stable:
                    initial = ids
                for label, vote in votes().items():
                    if vote[0] > local.get(label,(0,))[0]:
                        local[label] = vote

    def test_same_identity(self):
        hits = combine(self.frame, [], lambda *_: result(["AS","AS"]), .5)
        self.assertEqual([h[0] for h in hits], ["AS"])

    def test_limit(self):
        hits = combine(self.frame, [], lambda *_: result(["AS","2C","3H","4D"]), .5)
        self.assertEqual(len(hits), 3)

    def test_rotated_coordinates(self):
        responses = iter([result([]), result(["7H"]), result(["7H"])])
        hits = combine(self.frame, [(self.frame,np.eye(3))], lambda *_: next(responses), .5)
        np.testing.assert_allclose(hits[0][2][0], [3,37])

