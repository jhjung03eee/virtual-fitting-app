"""시장조사 총장: 분류 경계, 선호별 목표, 점수와 추정 경로의 일관성."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'app'))
from length_fit import LENGTH_RULES, TORSO_RULES, make_length_reference, torso_length_cm
from size_fit import SizeChart, recommend
from size_unknown import Prediction, _simulate, recommend_unknown


class TestUserLength(unittest.TestCase):
    """평소 잘 맞는 상의 총장을 직접 넣으면 그 값이 목표가 된다 (2026-12-05)."""

    CHART = SizeChart('내 옷 총장', 'upper', {'S': {'chest': 53, 'length': 66},
                                           'M': {'chest': 53, 'length': 70},
                                           'L': {'chest': 53, 'length': 74}})

    def test_user_length_replaces_market_target(self):
        ref = make_length_reference(180, '남', user_length_cm=74)
        self.assertEqual(ref.target_cm, 74)
        self.assertEqual(recommend(self.CHART, {'chest': 48}, ref).best.size, 'L')
        self.assertEqual(recommend(self.CHART, {'chest': 48},
                                   make_length_reference(180, '남', user_length_cm=66)).best.size, 'S')

    def test_user_length_without_height_uses_relative_labels(self):
        ref = make_length_reference(None, None, user_length_cm=70)
        rec = recommend(self.CHART, {'chest': 48}, ref)
        self.assertEqual(rec.best.size, 'M')
        labels = {f.size: next(d.label for d in f.dimensions if d.dimension == 'length') for f in rec.ranked}
        self.assertEqual(labels, {'S': '짧음', 'M': '적당', 'L': '김'})

    def test_user_length_flows_through_estimate(self):
        result = recommend_unknown(self.CHART, '남', 180, 70, samples=50, user_length_cm=74)
        self.assertEqual(result.prediction.length_reference.target_cm, 74)

    def test_user_length_range(self):
        for bad in (30, 140, float("nan")):
            with self.assertRaises(ValueError):
                make_length_reference(180, '남', user_length_cm=bad)


class TestMarketLength(unittest.TestCase):
    def test_calibration_counts_and_cm_bands(self):
        """라벨은 키 비율이 아니라 목표 총장 ±3cm 구간 (2026-12-06)."""
        self.assertEqual(sum(sum(s['sample_counts'].values()) for s in LENGTH_RULES['sex'].values()), 75)
        for sex in ('남', '여'):
            ref = make_length_reference(170, sex)
            t = ref.target_cm
            for length, expected in [(t - 3.01, '짧음'), (t - 2.99, '적당'), (t, '적당'),
                                     (t + 2.99, '적당'), (t + 3.01, '김')]:
                self.assertEqual(ref.classify(length), expected)

    def test_missing_context_and_invalid_values(self):
        self.assertIsNone(make_length_reference(180, None))
        self.assertIsNone(make_length_reference(None, '남'))
        for h, sx, pref in [(float('nan'), '남', '롱'), (float('inf'), '여', '롱'),
                            (18, '남', '롱'), (180, 'unknown', '롱'), (180, '남', 'invalid')]:
            with self.assertRaises(ValueError):
                make_length_reference(h, sx, pref)

    def test_target_is_sizekorea_torso_plus_offset(self):
        """목표 총장 = 사이즈코리아 몸통 길이(키, 몸무게) + 시장조사 스탠다드 보정 (12/7). 몸무게를 모르면 키로 채운다."""
        ref = make_length_reference(180, '남', weight_kg=75)
        self.assertAlmostEqual(ref.target_cm, torso_length_cm('m', 180, 75) + TORSO_RULES['offset_cm']['m'])
        w = TORSO_RULES['weight_from_height']['m']
        self.assertAlmostEqual(make_length_reference(180, '남').target_cm,
                               torso_length_cm('m', 180, w['a'] + w['b_height'] * 180) + TORSO_RULES['offset_cm']['m'])
        self.assertGreater(make_length_reference(180, '남', weight_kg=95).target_cm, ref.target_cm)   # 몸무게도 반영
        t = ref.target_cm
        chart = SizeChart('총장 비교', 'upper', {'S': {'chest': 53, 'length': t - 6},
                                             'M': {'chest': 53, 'length': t},
                                             'L': {'chest': 53, 'length': t + 6}})
        rec = recommend(chart, {'chest': 48}, ref)
        self.assertEqual(rec.best.size, 'M')
        self.assertEqual(next(d.label for d in rec.best.dimensions if d.dimension == 'length'), '적당')

    def test_monte_carlo_uses_same_fixed_length_reference(self):
        ref = make_length_reference(180, '남', '롱')
        chart = SizeChart('분포 비교', 'upper', {'S': {'chest': 53, 'length': 65},
                                             'L': {'chest': 53, 'length': 78.4}})
        pred = Prediction({'chest_circumference_cm': 96}, {'chest_circumference_cm': 1}, {},
                          seed=42, length_reference=ref)
        self.assertEqual(_simulate(chart, pred, 100)[0], {'S': 0, 'L': 1})
        result = recommend_unknown(chart, '남', 180, 70, measured={'chest_circumference_cm': 96,
                                   'shoulder_cm': 44}, samples=50, length_preference='롱')
        self.assertEqual(result.point_best, 'L')
        self.assertEqual(result.recommendation.best.size, 'L')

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
        self.assertEqual(recommend(lower, {'waist': 40}, ref), recommend(lower, {'waist': 40}))  # 키 기준 목표는 하의에 안 씀

    def test_lower_uses_my_pants_length(self):
        """하의: 내 바지 총장을 넣으면 ±3cm로 비교하고 0.3을 점수에 더한다 (12/6)."""
        pants = SizeChart('바지', 'lower', {'M': {'waist': 43, 'length': 98},
                                           'L': {'waist': 43, 'length': 104}})
        ref = make_length_reference(None, None, user_length_cm=103)
        rec = recommend(pants, {'waist': 40}, ref)
        self.assertEqual(rec.best.size, 'L')            # 허리는 같고 총장이 내 바지에 가까움
        by = {f.size: next(d for d in f.dimensions if d.dimension == 'length') for f in rec.ranked}
        self.assertEqual((by['M'].ease_cm, by['M'].label), (-5.0, '짧음'))
        self.assertEqual((by['L'].ease_cm, by['L'].label), (1.0, '적당'))
        self.assertAlmostEqual(next(f for f in rec.ranked if f.size == 'M').score, 1.5)   # 0.3 × 5
        self.assertTrue(any('바지 총장' in n for n in rec.notes))


if __name__ == '__main__':
    unittest.main()
