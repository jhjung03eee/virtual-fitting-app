"""선택형 가슴 실험의 격리, 경계 및 실제 추천·시뮬레이션 경로 확인."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from chest_fit import CHEST_RULES, ChestReference, make_chest_reference
from length_fit import make_length_reference
from size_fit import SizeChart, evaluate_size, recommend
from size_unknown import Prediction, _simulate, predict, recommend_unknown


class TestMarketChest(unittest.TestCase):
    def setUp(self):
        self.chart = SizeChart('비교', 'upper', {
            'S': {'chest': 53, 'shoulder': 44, 'length': 72.5, 'sleeve': 23},
            'M': {'chest': 61.55, 'shoulder': 44, 'length': 72.5, 'sleeve': 23},
            'L': {'chest': 63.7, 'shoulder': 44, 'length': 72.5, 'sleeve': 23}})
        self.body = {'chest': 48, 'shoulder': 44, 'sleeve': 80, 'sleeve_elbow': 51}

    def test_default_off_and_validation(self):
        self.assertFalse(CHEST_RULES['default_enabled'])
        self.assertEqual(sum(sum(s['sample_counts'].values()) for s in CHEST_RULES['sex'].values()), 64)
        self.assertIsNone(make_chest_reference(False, 'unknown', 'invalid'))
        self.assertEqual(make_chest_reference(True, '남').sex, 'm')
        self.assertEqual(make_chest_reference(True, 'female').sex, 'f')
        for sex, pref in [(None, '레귤러'), ('unknown', '레귤러'), ('남', 'invalid')]:
            with self.assertRaises(ValueError):
                make_chest_reference(True, sex, pref)

    def test_boundaries_and_negative_guard(self):
        for sx, low, high in [('m', 10.9, 15.15), ('f', 4.55, 10.5)]:
            ref = ChestReference(sx)
            for value, label in [(-.01, '작음'), (-1e-8, '작음'), (0, '슬림핏'), (low-.001, '슬림핏'),
                                 (low, '레귤러'), (high-.001, '레귤러'), (high, '오버핏')]:
                self.assertEqual(ref.classify(value), label)
            for invalid in [float('nan'), float('inf'), -float('inf')]:
                with self.assertRaises(ValueError):
                    ref.classify(invalid)

    def test_preference_changes_target_and_ranking_not_label(self):
        ref = make_length_reference(180, '남')
        self.assertEqual(recommend(self.chart, self.body, ref).best.size, 'S')
        for pref, expected in [('레귤러', 'M'), ('오버핏', 'L')]:
            ctx = ChestReference('m', pref)
            result = recommend(self.chart, self.body, ref, ctx)
            self.assertEqual(result.best.size, expected)
            self.assertEqual(ctx.classify(13.55), '레귤러')
        self.assertEqual(ChestReference('m', '슬림핏').classify(13.55), '레귤러')

    def test_other_dimensions_and_penalty_unchanged(self):
        ref, ctx = make_length_reference(180, '남'), ChestReference('m')
        old = evaluate_size(self.chart, 'M', self.body, ref)
        new = evaluate_size(self.chart, 'M', self.body, ref, ctx)
        self.assertEqual([d for d in old.dimensions if d.dimension != 'chest'],
                         [d for d in new.dimensions if d.dimension != 'chest'])
        self.assertEqual(next(d for d in new.dimensions if d.dimension == 'chest').ease_cm, 13.55)
        tiny = SizeChart('경고', 'upper', {'S': {'chest': 47}, 'M': {'chest': 70}})
        result = recommend(tiny, {'chest': 48}, chest_reference=ctx)
        self.assertEqual(result.best.size, 'M')
        small = next(f for f in result.ranked if f.size == 'S')
        self.assertFalse(small.wearable)
        self.assertEqual(small.dimensions[0].label, '작음')
        self.assertAlmostEqual(small.score, 17.55)  # |(-1)-13.55| + 3*1

    def test_lower_and_explicit_off_have_identical_results(self):
        lower = SizeChart('하의', 'lower', {'S': {'waist': 40}, 'M': {'waist': 43}})
        self.assertEqual(recommend(lower, {'waist': 40}),
                         recommend(lower, {'waist': 40}, chest_reference=ChestReference('m')))
        args = (self.chart, '남', 180, 70)
        self.assertEqual(recommend_unknown(*args, samples=80),
                         recommend_unknown(*args, samples=80, market_chest=False, chest_preference='오버핏'))
        self.assertEqual(recommend_unknown(lower, '여', 165, 55, samples=80),
                         recommend_unknown(lower, '여', 165, 55, samples=80, market_chest=True))

    def test_prediction_seed_and_error_model_are_identical(self):
        old = predict('upper', '남', 180, 70, age=25)
        new = predict('upper', '남', 180, 70, age=25, market_chest=True)
        for field in ['profile', 'sd', 'corr', 'sources', 'seed', 'length_reference']:
            self.assertEqual(getattr(old, field), getattr(new, field))
        self.assertEqual(new.chest_reference, ChestReference('m'))

    def test_point_and_simulation_share_experimental_reference(self):
        pred = Prediction({'chest_circumference_cm': 96}, {}, {},
                          chest_reference=ChestReference('m'))
        probs, labels = _simulate(self.chart, pred, 100)
        self.assertEqual(probs, {'S': 0, 'M': 1, 'L': 0})
        self.assertEqual(labels['S'], {'tight': 1, 'loose': 0})
        self.assertEqual(labels['L'], {'tight': 0, 'loose': 1})
        result = recommend_unknown(self.chart, '남', 180, 70,
                                   measured={'chest_circumference_cm': 96, 'shoulder_cm': 44,
                                             'reach_wrist_cm': 80, 'reach_elbow_cm': 51},
                                   samples=80, market_chest=True)
        self.assertEqual(result.point_best, 'M')
        self.assertEqual(result.recommendation.best.size, 'M')
        self.assertEqual(result.probabilities['M'], 1)
        self.assertEqual(result.boundary_hint(), '')


if __name__ == '__main__':
    unittest.main()
