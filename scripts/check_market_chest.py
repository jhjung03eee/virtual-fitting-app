"""외부 시장조사 엑셀로 가슴 실험 기준을 재계산한다. 개인별 행은 출력하지 않는다.

    python scripts/check_market_chest.py "C:/path/시장조사.xlsx"

openpyxl 필요. 원본·구매후기는 저장소에 포함하지 않는다.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from chest_fit import CHEST_RULES, CHEST_PREFERENCES, ChestReference
from size_unknown import MODEL_PATH, predict, to_chart_body


def classify(ease, cutoffs):
    return sum(round(ease, 6) >= cut for cut in cutoffs)


def calibrate(rows):
    """라벨별 재현율 평균을 최대로 하는 두 경계. 동률이면 전체 일치 건수 우선."""
    values = sorted({r['ease'] for r in rows})
    cuts = [(a+b)/2 for a, b in zip(values, values[1:])]
    totals = Counter(r['label'] for r in rows)
    if set(totals) != {0, 1, 2}:
        raise ValueError('슬림핏·레귤러·오버핏 표본이 모두 필요합니다.')
    candidates = []
    for i, low in enumerate(cuts):
        for high in cuts[i+1:]:
            matches = Counter(r['label'] for r in rows if classify(r['ease'], (low, high)) == r['label'])
            macro = sum(matches[k]/totals[k] for k in totals)/3
            candidates.append((macro, sum(matches.values()), -low, -high))
    if not candidates:
        raise ValueError('경계를 나눌 서로 다른 여유분 값이 부족합니다.')
    macro, matches, neg_low, neg_high = max(candidates)
    return [round(-neg_low, 6), round(-neg_high, 6)], matches, macro


def read_rows(sheet):
    """공유 엑셀의 명시된 열을 읽되 체중 미기록은 추정·대치하지 않는다."""
    rows, missing_weight = [], 0
    for row in sheet.iter_rows(values_only=True):
        if not isinstance(row[0], (int, float)):
            continue
        if row[3] in (None, '', '-'):
            missing_weight += 1
            continue
        label = CHEST_PREFERENCES.index(str(row[10]).strip())
        sex = {'남': 'm', '여': 'f'}[str(row[12]).strip()]
        pred = predict('upper', sex, float(row[2]), float(row[3]))
        ease = round(float(row[7]) - to_chart_body(pred.profile)['chest'], 6)
        rows.append({'sex': sex, 'label': label, 'ease': ease, 'product': row[13] or row[1]})
    return rows, missing_weight


def audit(workbook_path):
    from openpyxl import load_workbook
    assert hashlib.sha256(Path(MODEL_PATH).read_bytes()).hexdigest() == CHEST_RULES['body_model_sha256'], \
        'Body regression model changed; recalibration is needed'
    digest = hashlib.sha256(workbook_path.read_bytes()).hexdigest()
    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    try:
        rows, missing = read_rows(workbook['피팅모델'])
        reviews, review_missing = read_rows(workbook['구매후기'])
    finally:
        workbook.close()
    result = {'source_sha256': digest, 'sample_count': len(rows), 'excluded_missing_weight': missing,
              'review_excluded_missing_weight': review_missing, 'sex': {}}
    same, operational, cross, cross_guarded = 0, 0, 0, 0
    for sex in ('m', 'f'):
        group = [r for r in rows if r['sex'] == sex]
        cuts, matches, macro = calibrate(group)
        targets = {label: statistics.median(r['ease'] for r in group if r['label'] == i)
                   for i, label in enumerate(CHEST_PREFERENCES)}
        result['sex'][sex] = {'cutoffs_cm': cuts, 'target_ease_cm': targets,
                             'matches': matches, 'macro_recall': macro}
        same += matches
        operational += sum(r['ease'] >= 0 and classify(r['ease'], cuts) == r['label'] for r in group)
        for product in {r['product'] for r in group}:
            train = [r for r in group if r['product'] != product]
            held = [r for r in group if r['product'] == product]
            held_cuts, _, _ = calibrate(train)
            cross += sum(classify(r['ease'], held_cuts) == r['label'] for r in held)
            cross_guarded += sum(r['ease'] >= 0 and classify(r['ease'], held_cuts) == r['label'] for r in held)
        expected = CHEST_RULES['sex'][sex]
        assert cuts == expected['cutoffs_cm'], (sex, 'cutoffs changed', cuts)
        assert all(abs(targets[k]-v) < 1e-6 for k, v in expected['target_ease_cm'].items())
    result['checks'] = {
        'three_class_same_data_matches': [same, len(rows)],
        'guarded_same_data_matches': [operational, len(rows)],
        'three_class_leave_product_out_matches': [cross, len(rows)],
        'guarded_leave_product_out_matches': [cross_guarded, len(rows)],
        'separate_review_label_matches': [sum(
            ChestReference(r['sex']).classify(r['ease']) == CHEST_PREFERENCES[r['label']]
            for r in reviews), len(reviews)]}
    assert digest == CHEST_RULES['source_sha256'], 'Workbook differs from saved calibration source'
    for key, value in CHEST_RULES['checks'].items():
        assert value == result['checks'][key], (key, value, result['checks'][key])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.workbook), ensure_ascii=False, indent=2))
