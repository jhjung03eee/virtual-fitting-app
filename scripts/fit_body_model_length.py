"""치수를 모를 때의 회귀식에 **길이 항목**을 더해 상의 총장과 소매를 판정에 넣는다 (docs/PLAN.md F-42, F-43).

    python scripts/fit_body_model_length.py <body_len.csv> [--model data/body_models/sizekorea8_2020.json]

- length       몸통 길이 = 004 목뒤높이 − 013 샅높이 (126 몸통수직길이와 동일).
               과거 실험 재현용이며 현재 앱의 총장은 별도 시장조사 기준으로 계산한다.
- sleeve       목 뒤 가운데 ~ 손목 = 목뒤어깨사이길이 ÷ 2 + 팔길이.
- sleeve_elbow 목 뒤 가운데 ~ 팔꿈치 = 목뒤어깨사이길이 ÷ 2 + 위팔길이.
               옷 쪽은 어깨너비 ÷ 2 + 소매길이. 어깨 절반을 더해야 어깨선이 팔로 내려간 드롭숄더도 같은 기준으로 비교된다.

성별마다 기존 `parts`(키, 몸무게)와 `parts_age`(키, 몸무게, 나이)에 위 항목을 추가하고,
모든 부위 쌍의 잔차 상관 중 새 항목이 낀 것을 `resid_corr`, `resid_corr_age` 에 덧붙인다.
기존 부위(어깨, 가슴, 허리) 계수와 그 사이 상관은 건드리지 않는다.

CSV 열: sex(M/F), age, height, weight, shoulder, bust, waist, neck_back_height, crotch_height,
neck_shoulder_across, upper_arm, arm (cm). `make_body_len_csv.py` 형식. **원자료는 저장소에 올리지 않는다** — 계수만 커밋한다.
"""
import argparse
import csv
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OTHERS = {'shoulder': 'shoulder', 'chest': 'bust', 'waist': 'waist'}
NEW = ('length', 'sleeve', 'sleeve_elbow')
RAW = ('height', 'weight', 'age', 'shoulder', 'bust', 'waist', 'neck_back_height', 'crotch_height',
       'neck_shoulder_across', 'upper_arm', 'arm')


def load(path):
    people = {'m': [], 'f': []}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            sx = {'M': 'm', 'F': 'f'}.get(r['sex'].strip())
            try:
                v = {k: float(r[k]) for k in RAW}
            except (KeyError, ValueError):
                continue
            v['length'] = v['neck_back_height'] - v['crotch_height']
            v['sleeve'] = v['neck_shoulder_across'] / 2 + v['arm']
            v['sleeve_elbow'] = v['neck_shoulder_across'] / 2 + v['upper_arm']
            if (sx and 120 <= v['height'] <= 220 and 30 <= v['weight'] <= 200 and 30 <= v['length'] <= 110
                    and 50 <= v['sleeve'] <= 110 and 30 <= v['sleeve_elbow'] < v['sleeve']):
                people[sx].append(v)
    return people


def fit(train, test, cols, target):
    design = lambda rows: np.array([[1.0] + [p[c] for c in cols] for p in rows])   # noqa: E731
    xtr, xte = design(train), design(test)
    ytr, yte = np.array([p[target] for p in train]), np.array([p[target] for p in test])
    c, *_ = np.linalg.lstsq(xtr, ytr, rcond=None)
    res, err = ytr - xtr @ c, yte - xte @ c
    out = {'a': round(float(c[0]), 4), 'b_height': round(float(c[1]), 5), 'c_weight': round(float(c[2]), 5)}
    if len(cols) == 3:
        out['d_age'] = round(float(c[3]), 5)
    out.update({'resid_sd_cm': round(float(np.sqrt((res ** 2).sum() / (len(res) - len(cols) - 1))), 2),
                'test_mae_cm': round(float(np.abs(err).mean()), 2),
                'test_rmse_cm': round(float(np.sqrt((err ** 2).mean())), 2)})
    return out, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--model', default=os.path.join(ROOT, 'data', 'body_models', 'sizekorea8_2020.json'))
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    with open(a.model, encoding='utf-8') as f:
        model = json.load(f)
    people = load(a.data)
    rng = random.Random(a.seed)
    model['columns']['length'] = '004. 목뒤높이 − 013. 샅높이 (126. 몸통수직길이와 동일, 과거 회귀 재현용; 현재 총장은 시장조사 기준 사용)'
    model['columns']['sleeve'] = '목뒤어깨사이길이 ÷ 2 + 팔길이 (목 뒤~손목, 어깨너비 ÷ 2 + 소매길이와 비교)'
    model['columns']['sleeve_elbow'] = '목뒤어깨사이길이 ÷ 2 + 위팔길이 (목 뒤~팔꿈치, 반팔 소매 끝 위치)'
    model['length_method'] = ('길이 항목(몸통 길이, 목 뒤~손목, 목 뒤~팔꿈치) 식: 성별 선형 회귀, 키·몸무게 / 키·몸무게·나이. '
                              f'사이즈코리아 8차(2020~24) 공개용 치수 데이터, 무작위 80/20 seed {a.seed}. '
                              'scripts/fit_body_model_length.py')
    for sx, ps in people.items():
        rng.shuffle(ps)
        cut = int(len(ps) * 0.8)
        train, test = ps[:cut], ps[cut:]
        m = model['sex'][sx]
        print(f'\n[{sx}] 학습 {len(train)}명, 평가 {len(test)}명, 평균',
              {k: round(float(np.mean([p[k] for p in ps])), 1) for k in NEW})
        for key, corr_key, cols in (('parts', 'resid_corr', ('height', 'weight')),
                                    ('parts_age', 'resid_corr_age', ('height', 'weight', 'age'))):
            res = {}
            for part in NEW:
                m[key][part], res[part] = fit(train, test, cols, part)
            for part, col in OTHERS.items():
                _, res[part] = fit(train, test, cols, col)
            names = list(OTHERS) + list(NEW)
            for i, p in enumerate(names):
                for q in names[i + 1:]:
                    if p in NEW or q in NEW:
                        m[corr_key][f'{p}|{q}'] = round(float(np.corrcoef(res[p], res[q])[0, 1]), 3)
            print(f'  {key:9s} 평가 MAE', {p: m[key][p]['test_mae_cm'] for p in NEW})
    with open(a.model, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(model, f, ensure_ascii=False, indent=1)
    print('\n저장:', a.model)


if __name__ == '__main__':
    main()
