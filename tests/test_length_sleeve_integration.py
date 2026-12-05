"""PR22 소매와 시장조사 총장을 같은 추천 경로에서 사용하는지 확인한다."""
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from length_fit import make_length_reference
from size_fit import SizeChart, recommend
from size_unknown import predict, recommend_unknown, size_input_mode


class TestLengthSleeveIntegration(unittest.TestCase):
    def test_real_chart_has_length_and_short_sleeve_without_double_shoulder(self):
        raw = json.loads((ROOT / 'data/size_charts/uniqlo_crew_tee_navy.json').read_text(encoding='utf8'))
        chart = SizeChart.from_dict(raw)
        for sex, height, weight in [('남', 175, 70), ('여', 165, 55)]:
            result = recommend_unknown(chart, sex, height, weight, samples=100, length_preference='롱')
            ref = make_length_reference(height, sex, '롱')
            self.assertEqual(result.prediction.length_reference, ref)
            self.assertNotIn('torso_length_cm', result.prediction.profile)
            self.assertAlmostEqual(sum(result.probabilities.values()), 1)
            for fit in result.recommendation.ranked:
                by = {d.dimension: d for d in fit.dimensions}
                self.assertAlmostEqual(by['length'].body_cm, ref.target_cm)
                self.assertEqual(by['sleeve'].garment_cm, chart.sizes[fit.size]['back_sleeve'])
                self.assertIn(by['sleeve'].label, ['짧은 반팔', '반팔', '긴 반팔', '팔꿈치 덮음'])

    def test_long_sleeve_penalty_added_once_and_length_not_scored(self):
        ref = make_length_reference(180, '남')
        chart = SizeChart('긴팔 통합', 'upper', {'M': {'chest': 53, 'shoulder': 44.5,
                          'length': ref.target_cm + 3, 'sleeve': 61.75}})
        rec = recommend(chart, {'chest': 48, 'shoulder': 44, 'sleeve': 80, 'sleeve_elbow': 55}, ref)
        # 가슴/어깨 벌점 0, 총장은 라벨만, 소매: 44.5/2+61.75-80=4, 목표 2 -> .3*2
        self.assertEqual(rec.best.score, 0.6)
        self.assertEqual(next(d for d in rec.best.dimensions if d.dimension == 'length').label, '롱')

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
