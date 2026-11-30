"""치수를 모를 때의 회귀식에 **몸통 길이**(목 뒤부터 가랑이까지)를 더해 상의 총장을 판정에 넣는다.

    python scripts/fit_body_model_length.py <body_len.csv> [--model data/body_models/sizekorea8_2020.json]

몸통 길이 = 003 목뒤높이 − 009 샅높이 (사이즈코리아 8차 공개용 직접측정, cm).
옷 총장(목옆점에서 밑단까지)과 비교하면 '밑단이 가랑이 높이보다 몇 cm 아래(+)/위(−)에 오는지'가 된다.
목옆점과 목뒤점 높이는 거의 같다(3D 측정 평균 차이 1cm 안).

성별마다 기존 `parts`(키, 몸무게)와 `parts_age`(키, 몸무게, 나이)에 `length` 를 추가하고,
기존 부위(어깨, 가슴, 허리)와의 잔차 상관을 `resid_corr`, `resid_corr_age` 에 덧붙인다.
기존 부위 계수는 건드리지 않는다. 키, 몸무게 식의 상관도 공개용 데이터로 계산한다(기존 식과 같은 조사, 같은 부위).

CSV 열: sex(M/F), age, height, weight, shoulder, bust, waist, neck_back_height, crotch_height (cm).
**원자료는 저장소에 올리지 않는다** — 계수만 커밋한다.
"""
import argparse
import csv
import json
import os
import random

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OTHERS = {'shoulder': 'shoulder', 'chest': 'bust', 'waist': 'waist'}


def load(path):
    people = {'m': [], 'f': []}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            sx = {'M': 'm', 'F': 'f'}.get(r['sex'].strip())
            try:
                v = {k: float(r[k]) for k in ('height', 'weight', 'age', 'shoulder', 'bust', 'waist',
                                             'neck_back_height', 'crotch_height')}
            except (KeyError, ValueError):
                continue
            v['length'] = v['neck_back_height'] - v['crotch_height']
            if sx and 120 <= v['height'] <= 220 and 30 <= v['weight'] <= 200 and 30 <= v['length'] <= 110:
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
    model['columns']['length'] = '003. 목뒤높이 − 009. 샅높이 (공개용 직접측정, 상의 총장과 비교)'
    model['length_method'] = ('몸통 길이(목뒤높이 − 샅높이) 식: 성별 선형 회귀, 키·몸무게 / 키·몸무게·나이. '
                              f'사이즈코리아 8차(2020~24) 공개용 치수 데이터, 무작위 80/20 seed {a.seed}. '
                              'scripts/fit_body_model_length.py')
    for sx, ps in people.items():
        rng.shuffle(ps)
        cut = int(len(ps) * 0.8)
        train, test = ps[:cut], ps[cut:]
        m = model['sex'][sx]
        print(f'\n[{sx}] 학습 {len(train)}명, 평가 {len(test)}명, 몸통 길이 평균 {np.mean([p["length"] for p in ps]):.1f}cm')
        for key, corr_key, cols in (('parts', 'resid_corr', ('height', 'weight')),
                                    ('parts_age', 'resid_corr_age', ('height', 'weight', 'age'))):
            coef, res_len = fit(train, test, cols, 'length')
            m[key]['length'] = coef
            for part, col in OTHERS.items():
                _, res = fit(train, test, cols, col)
                m[corr_key][f'{part}|length'] = round(float(np.corrcoef(res, res_len)[0, 1]), 3)
            print(f'  {key:9s} 평가 MAE {coef["test_mae_cm"]:.2f}cm, 잔차 상관',
                  {k: v for k, v in m[corr_key].items() if 'length' in k})
    with open(a.model, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(model, f, ensure_ascii=False, indent=1)
    print('\n저장:', a.model)


if __name__ == '__main__':
    main()
