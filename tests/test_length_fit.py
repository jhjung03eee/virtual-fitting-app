"""시장조사 총장: 분류 경계, 선호별 목표, 점수와 추정 경로의 일관성."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from length_fit import LENGTH_RULES, make_length_reference
from size_fit import SizeChart, recommend
from size_unknown import Prediction, _simulate, recommend_unknown


class TestMarketLength(unittest.TestCase):
    def test_calibration_counts_and_boundary_inclusion(self):
        self.assertEqual(sum(sum(s['sample_counts'].values()) for s in LENGTH_RULES['sex'].values()), 75)
        for sex, low, high in [('남', .372, .415), ('여', .337, .393)]:
            ref = make_length_reference(170, sex)
            for length, expected in [(170 * low - .0001, '크롭'), (170 * low, '스탠다드'),
                                     (170 * high - .0001, '스탠다드'), (170 * high, '롱')]:
                self.assertEqual(ref.classify(length), expected)

    def test_missing_context_and_invalid_values(self):
        self.assertIsNone(make_length_reference(180, None))
        self.assertIsNone(make_length_reference(None, '남'))
        for h, sx, pref in [(float('nan'), '남', '롱'), (float('inf'), '여', '롱'),
                            (18, '남', '롱'), (180, 'unknown', '롱'), (180, '남', 'invalid')]:
            with self.assertRaises(ValueError):
                make_length_reference(h, sx, pref)

    def test_length_is_labeled_per_size_but_not_scored(self):
        """기장은 취향이라 점수에 넣지 않는다 (2026-12-05). 사이즈마다 크롭·스탠다드·롱 라벨만 붙인다."""
        ref = make_length_reference(180, '남')
        chart = SizeChart('총장 비교', 'upper', {'S': {'chest': 53, 'length': 65},
                                             'M': {'chest': 53, 'length': 72.5},
                                             'L': {'chest': 53, 'length': 78.4}})
        rec = recommend(chart, {'chest': 48}, ref)
        self.assertEqual([next(d.label for d in f.dimensions if d.dimension == 'length')
                          for f in sorted(rec.ranked, key=lambda f: f.size)],
                         ['롱', '스탠다드', '크롭'])  # L, M, S 문자 순
        self.assertEqual({f.score for f in rec.ranked}, {0.0})  # 가슴이 같으면 총장으로 순위가 갈리지 않는다

    def test_monte_carlo_ignores_length(self):
        ref = make_length_reference(180, '남')
        chart = SizeChart('분포 비교', 'upper', {'S': {'chest': 50, 'length': 65},
                                             'L': {'chest': 53, 'length': 78.4}})
        with_ref = Prediction({'chest_circumference_cm': 92}, {'chest_circumference_cm': 1}, {},
                              seed=42, length_reference=ref)
        without = Prediction({'chest_circumference_cm': 92}, {'chest_circumference_cm': 1}, {}, seed=42)
        self.assertEqual(_simulate(chart, with_ref, 100)[0], _simulate(chart, without, 100)[0])

    def test_length_never_overrides_undersize_guard(self):
        ref = make_length_reference(180, '남')
        chart = SizeChart('가슴 우선', 'upper', {'S': {'chest': 47, 'length': ref.target_cm},
                                             'L': {'chest': 53, 'length': ref.target_cm + 10}})
        rec = recommend(chart, {'chest': 48}, ref)
        self.assertEqual(rec.best.size, 'L')
        self.assertFalse(next(f for f in rec.ranked if f.size == 'S').wearable)

    def test_missing_length_excluded_for_all_and_lower_unchanged(self):
        ref = make_length_reference(180, '남')
        chart = SizeChart('누락', 'upper', {'S': {'chest': 53}, 'L': {'chest': 53, 'length': 90}})
        rec = recommend(chart, {'chest': 48}, ref)
        self.assertEqual(rec.ranked[0].score, rec.ranked[1].score)
        self.assertTrue(any('일부 사이즈' in n for n in rec.notes))
        self.assertFalse(any(d.dimension == 'length' for f in rec.ranked for d in f.dimensions))
        lower = SizeChart('바지', 'lower', {'M': {'waist': 43, 'length': 100}})
        self.assertEqual(recommend(lower, {'waist': 40}, ref), recommend(lower, {'waist': 40}))


if __name__ == '__main__':
    unittest.main()
