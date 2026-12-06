"""PR22 소매와 시장조사 총장을 같은 추천 경로에서 사용하는지 확인한다."""
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from length_fit import make_length_reference
from size_fit import SizeChart, overall_ease, overall_label, recommend
from size_unknown import predict, recommend_unknown, size_input_mode


class TestUserSleeve(unittest.TestCase):
    """'치수를 알아요'의 소매길이 = 잘 맞는 상의 소매길이. 옷 대 옷으로 비교한다 (2026-12-05)."""

    def test_compares_sleeve_to_sleeve_and_scores(self):
        chart = SizeChart('소매', 'upper', {'M': {'chest': 53, 'shoulder': 44, 'sleeve': 20},
                                          'L': {'chest': 53, 'shoulder': 44, 'sleeve': 24}})
        rec = recommend(chart, {'chest': 48, 'shoulder': 44, 'user_sleeve': 24})
        self.assertEqual(rec.best.size, 'L')
        by = {f.size: next(d for d in f.dimensions if d.dimension == 'sleeve') for f in rec.ranked}
        self.assertEqual((by['M'].ease_cm, by['M'].label), (-4.0, '짧음'))
        self.assertEqual((by['L'].ease_cm, by['L'].label), (0.0, '적당'))
        self.assertFalse(any('사용하지 않았습니다' in n for n in rec.notes))

    def test_back_sleeve_chart_is_converted(self):
        chart = SizeChart('등중심', 'upper', {'M': {'chest': 53, 'shoulder': 43, 'back_sleeve': 42}})
        d = next(d for d in recommend(chart, {'chest': 48, 'user_sleeve': 23}).best.dimensions
                 if d.dimension == 'sleeve')
        self.assertEqual((d.garment_cm, d.ease_cm), (20.5, -2.5))  # 42 − 43/2

    def test_flows_through_estimate_and_range_check(self):
        chart = json.loads((ROOT / 'data' / 'size_charts' / 'uniqlo_crew_tee_navy.json').read_text(encoding='utf-8'))
        result = recommend_unknown(SizeChart.from_dict(chart), '남', 175, 70, samples=50, user_sleeve_cm=23)
        self.assertEqual(next(d for d in result.recommendation.best.dimensions
                              if d.dimension == 'sleeve').body_cm, 23)
        with self.assertRaises(ValueError):
            predict('upper', '남', 175, 70, user_sleeve_cm=200)


class TestOverallFit(unittest.TestCase):
    """사이즈별 종합 핏: 점수 항목의 (여유분 − 목표)를 중요도로 평균한 부호 있는 값 (2026-12-06)."""

    def test_known_example_signed_total(self):
        chart = SizeChart.from_dict(json.loads(
            (ROOT / 'data' / 'size_charts' / 'uniqlo_crew_tee_navy.json').read_text(encoding='utf-8')))
        rec = recommend(chart, {'chest': 49, 'shoulder': 46, 'user_sleeve': 23},
                        make_length_reference(175, '남', user_length_cm=65))
        by = {f.size: f for f in rec.ranked}
        # M: (−2.5 − 2.1 + 0.9 − 0.75) / 2.2 = −2.02 → 가슴 환산 +3.0 경계 아래 → 타이트
        self.assertEqual({s: overall_label('upper', by[s]) for s in by}, {'M': '타이트', 'L': '레귤러', 'XL': '루즈'})
        self.assertEqual(rec.best.size, 'L')     # 사이즈를 고르는 점수는 그대로

    def test_small_chest_is_small_even_if_long(self):
        chart = SizeChart('작은 가슴', 'upper', {'M': {'chest': 47, 'shoulder': 50, 'length': 100}})
        fit = recommend(chart, {'chest': 48, 'shoulder': 44}, make_length_reference(175, '남')).best
        self.assertGreater(overall_ease('upper', fit), 0)   # 어깨, 총장이 커서 종합 점수는 +
        self.assertEqual(overall_label('upper', fit), '작음')

    def test_recommend_by_signed_total_and_guard_short_length(self):
        """추천 = 종합 여유가 목표(+5)에 가장 가까운 사이즈. 총장이 3cm 넘게 짧으면 후보에서 뺀다 (12/6)."""
        ref = make_length_reference(None, None, user_length_cm=70)
        # S: 가슴 +4 레귤러지만 총장 −7 짧음, 어깨 +9 → 부호 평균은 레귤러처럼 보이는 상쇄 사례
        chart = SizeChart('드롭숄더', 'upper', {'S': {'chest': 52, 'shoulder': 49, 'length': 63},
                                            'M': {'chest': 54, 'shoulder': 51, 'length': 67}})
        rec = recommend(chart, {'chest': 48, 'shoulder': 40}, ref)
        self.assertEqual(rec.best.size, 'M')
        # 총장 조건이 없으면 S가 목표에 더 가깝다
        no_len = recommend(chart, {'chest': 48, 'shoulder': 40})
        self.assertEqual(no_len.best.size, 'S')

    def test_short_sleeve_not_in_total(self):
        chart = SizeChart('반팔', 'upper', {'M': {'chest': 53, 'shoulder': 49, 'sleeve': 20}})   # 어깨 +5 = 목표
        fit = recommend(chart, {'chest': 48, 'shoulder': 44, 'sleeve': 80, 'sleeve_elbow': 55}).best
        self.assertIsNone(next(d for d in fit.dimensions if d.dimension == 'sleeve').ideal_ease)
        self.assertAlmostEqual(overall_ease('upper', fit), 0.0, places=1)   # 가슴, 어깨 모두 목표 → 종합 점수 0


class TestLengthSleeveIntegration(unittest.TestCase):
    def test_real_chart_has_length_and_short_sleeve_without_double_shoulder(self):
        raw = json.loads((ROOT / 'data/size_charts/uniqlo_crew_tee_navy.json').read_text(encoding='utf8'))
        chart = SizeChart.from_dict(raw)
        for sex, height, weight in [('남', 175, 70), ('여', 165, 55)]:
            result = recommend_unknown(chart, sex, height, weight, samples=100, length_preference='롱')
            ref = make_length_reference(height, sex, '롱', weight_kg=weight)
            self.assertEqual(result.prediction.length_reference, ref)
            self.assertNotIn('torso_length_cm', result.prediction.profile)
            self.assertAlmostEqual(sum(result.probabilities.values()), 1)
            for fit in result.recommendation.ranked:
                by = {d.dimension: d for d in fit.dimensions}
                self.assertAlmostEqual(by['length'].body_cm, ref.target_cm)
                self.assertEqual(by['sleeve'].garment_cm, chart.sizes[fit.size]['back_sleeve'])
                self.assertIn(by['sleeve'].label, ['짧은 반팔', '반팔', '긴 반팔', '팔꿈치 덮음'])

    def test_long_sleeve_and_length_penalties_are_added_once(self):
        ref = make_length_reference(180, '남')
        chart = SizeChart('긴팔 통합', 'upper', {'M': {'chest': 53, 'shoulder': 44.5,
                          'length': ref.target_cm + 4, 'sleeve': 61.75}})
        rec = recommend(chart, {'chest': 48, 'shoulder': 39.5, 'sleeve': 80, 'sleeve_elbow': 55}, ref)
        # 가슴 +5, 어깨 +5 벌점 0, 총장 .3*4, 소매: 44.5/2+61.75-80=4, 목표 4 -> 0 (12/6 어깨 +5, 긴팔 +4)
        self.assertEqual(rec.best.score, 1.2)
        self.assertEqual(next(d for d in rec.best.dimensions if d.dimension == 'length').label, '김')

    def test_raglan_skips_sleeve_without_blocking_market_length(self):
        chart = SizeChart('래글런', 'upper', {'M': {'chest': 53, 'length': 72, 'sleeve': 60}})
        rec = recommend(chart, {'chest': 48, 'sleeve': 80, 'sleeve_elbow': 55}, make_length_reference(180, '남'))
        self.assertEqual([d.dimension for d in rec.best.dimensions], ['chest', 'length'])

    def test_measured_width_mode_does_not_require_arm_measurements(self):
        fields = {'shoulder_cm': 44, 'chest_circumference_cm': 96}
        self.assertEqual(size_input_mode('upper', '남', 180, 70, fields), 'measured')
        pred = predict('upper', '남', 180, 70, age=30)
        self.assertIn('reach_wrist_cm', pred.profile)
        self.assertIn('reach_elbow_cm', pred.profile)


if __name__ == '__main__':
    unittest.main()
