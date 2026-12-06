"""여유분 계산과 사이즈 추천 — 이 프로젝트의 핵심 기능.

옷 치수표(단면 기준)와 추정된 몸 치수를 비교해 사이즈별 여유분을 구하고,
어떤 사이즈가 어떤 핏이 되는지 판정한다.

**용어**: 한국 쇼핑몰 치수표는 대부분 '단면'(flat, 눕혀서 잰 폭)으로 표기한다.
가슴단면 50cm 는 가슴둘레 100cm 에 대응한다. 폭은 단면, 총장·소매는 길이 cm로 계산한다.

측정 정확도의 한계는 body_measure 쪽에 있고, 이 모듈은 순수 계산이라
mediapipe 없이도 동작한다(테스트 가능).
"""
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional

from length_fit import LENGTH_OK_CM, LENGTH_RULES, LengthReference

# 핏 판정 구간 (단위 cm, 단면 기준 여유분 = 옷 단면 - 몸 단면)
# 근거: 상의 가슴단면은 몸 단면보다 3~7cm 크면 일반적인 레귤러 핏으로 입힌다.
#      값 자체는 국내 쇼핑몰 사이즈 가이드에서 흔히 쓰이는 범위를 참고한 것이고,
#      브랜드마다 다르므로 튜닝 가능한 상수로 둔다.
FIT_BANDS = {
    'upper': {
        'chest': [
            (-99.0, 0.0, '작음'),
            (0.0, 3.0, '타이트'),
            (3.0, 7.0, '레귤러'),
            (7.0, 12.0, '루즈'),
            (12.0, 99.0, '오버핏'),
        ],
        # 어깨 (12/6 시장조사): 몸 어깨는 사이즈코리아 어깨사이너비(직선)라 옷 어깨(솔기 사이)보다 작게 잰다.
        # 은재님 시장조사의 '레귤러' 옷: 실제 구매자 +5.1, 피팅 모델 +9.2 → 목표 +5, 구간을 예전 폭 그대로 +4.5 옮김
        'shoulder': [
            (-99.0, 3.0, '작음'),
            (3.0, 6.0, '레귤러'),
            (6.0, 8.5, '루즈'),
            (8.5, 99.0, '오버핏'),
        ],
        # PR22: 옷 목 뒤~소매 끝 − 신체 목 뒤~손목. 반팔은 팔꿈치 기준으로 따로 본다.
        # 긴팔 (12/6 시장조사): 레귤러 긴팔은 손목보다 +4.2 (25~75% +1.3 ~ +8.0) → 목표 +4, 구간 +2 옮김
        'sleeve': [
            (-99.0, -1.0, '짧음'),
            (-1.0, 7.0, '적당'),
            (7.0, 12.0, '김'),
            (12.0, 99.0, '아주 김'),
        ],
    },
    'lower': {
        'waist': [
            (-99.0, 0.0, '작음'),
            (0.0, 2.0, '타이트'),
            (2.0, 5.0, '레귤러'),
            (5.0, 99.0, '루즈'),
        ],
    },
}

# 사이즈 판정 항목. 엉덩이·허벅지·밑위는 제외한다.
# 상의 총장은 키·성별·기장 선호의 시장조사 기준으로 판정하고 중요도 0.3을 합산한다.
# 하의 총장은 내 바지 총장을 넣었을 때만 ±3cm로 비교해 0.3을 합산한다 (12/6). 키로 정한 목표는 아직 없어 비우면 표시만.
# 소매는 PR22 방식: 반팔은 팔꿈치 대비 표시만, 긴팔은 손목 대비 +4cm 목표(12/6 시장조사)로 점수에 반영한다.
SIZE_DIMENSIONS = {
    'upper': ('length', 'shoulder', 'chest', 'sleeve'),
    'lower': ('length', 'waist'),
}
SLEEVE_SHORT_BANDS = [
    (-99.0, -18.0, '짧은 반팔'),
    (-18.0, -7.0, '반팔'),
    (-7.0, 1.0, '긴 반팔'),
    (1.0, 99.0, '팔꿈치 덮음'),
]
# 직접 측정 입력 없이 회귀로만 사용하는 소매 항목과 총장 표시용 보조 값.
# user_sleeve: '치수를 알아요'에서 넣은 잘 맞는 상의의 소매길이 (몸 치수가 아니라 옷 치수).
ESTIMATED_BODY_KEYS = ('length', 'sleeve', 'sleeve_elbow', 'user_sleeve')
USER_SLEEVE_SIMILAR_CM = 2.0  # 내 옷 소매와 ±2cm 안이면 '적당'


def check_user_sleeve(value) -> float:
    """입력한 내 옷 소매길이 검사 (반팔 10cm대 ~ 긴팔 70cm대)."""
    v = float(value)
    if not math.isfinite(v) or not 5 <= v <= 90:
        raise ValueError('소매길이는 5~90cm로 입력해 주세요 (잘 맞는 상의를 눕혀 어깨 끝에서 소매 끝까지).')
    return v

# 추천 점수를 매길 때 어떤 항목을 얼마나 중요하게 볼지.
# 상의는 가슴이 맞아야 입을 수 있고 어깨는 어느 정도 여유가 허용된다.
DIMENSION_WEIGHT = {
    'chest': 1.0,
    'shoulder': 0.6,
    'waist': 1.0,
    'length': 0.3,
    'sleeve': 0.3,
}

# '가장 좋은 핏'으로 볼 여유분 목표치 (단면 cm). 점수는 이 값과의 거리로 계산한다.
IDEAL_EASE = {
    # 가슴 +5는 시장조사 실제 구매자 '레귤러' +4.4와 맞아 유지. 어깨 +5, 긴팔 소매 +4는 시장조사로 바꿈 (12/6)
    'upper': {'chest': 5.0, 'shoulder': 5.0, 'length': 0.0, 'sleeve': 4.0},
    'lower': {'waist': 3.0, 'length': 0.0},
}


def size_dimensions(chart) -> List[str]:
    """이 치수표에서 사이즈 판정에 쓰는 항목 (SIZE_DIMENSIONS ∩ 치수표 항목)."""
    used = SIZE_DIMENSIONS.get(chart.category, ())
    dims = [d for d in chart.dimensions() if d in used]
    if 'back_sleeve' in chart.dimensions() and 'sleeve' in used and 'sleeve' not in dims:
        dims.append('sleeve')
    return dims

# 사용자에게 보여줄 때 쓰는 항목 이름. 안내 문구에 'length'라고 적히면
# 무슨 항목인지 알 수 없다.
DIMENSION_KO = {
    'chest': '가슴단면', 'shoulder': '어깨너비', 'waist': '허리단면',
    'hip': '엉덩이단면', 'length': '총장', 'sleeve': '소매길이', 'back_sleeve': '등중심~소매',
    'cuff': '소매부리단면', 'armhole': '암홀', 'hem': '밑단단면',
    'thigh': '허벅지단면', 'rise': '밑위',
}


def ko(dimension: str) -> str:
    return DIMENSION_KO.get(dimension, dimension)


# 이 항목들은 "작으면 못 입는다"에 해당해 음수 여유분에 큰 벌점을 준다.
HARD_LIMIT_DIMENSIONS = ('chest', 'waist')
UNDERSIZE_PENALTY = 3.0


@dataclass
class SizeChart:
    """옷 한 벌의 사이즈별 치수표. 모든 값은 cm, 단면 기준."""
    name: str
    category: str  # 'upper' | 'lower'
    # {'M': {'chest': 52.0, 'shoulder': 45.0, 'length': 70.0}, ...}
    sizes: Dict[str, Dict[str, float]]
    source: str = ''  # 어디서 가져온 치수표인지 (출처 표기용)

    def dimensions(self) -> List[str]:
        keys = set()
        for row in self.sizes.values():
            keys.update(row)
        return sorted(keys)

    @classmethod
    def from_dict(cls, d: dict) -> 'SizeChart':
        return cls(name=d['name'], category=d['category'], sizes=d['sizes'],
                   source=d.get('source', ''))


@dataclass
class DimensionFit:
    dimension: str
    garment_cm: float
    body_cm: float
    ease_cm: float
    label: str
    ideal_ease: Optional[float] = None  # 점수에 쓴 목표 여유. None 이면 점수에 안 들어간 항목 (반팔 소매)


@dataclass
class SizeFit:
    size: str
    dimensions: List[DimensionFit]
    score: float  # 낮을수록 잘 맞음
    wearable: bool

    @property
    def summary(self) -> str:
        parts = [f'{d.dimension} {d.ease_cm:+.1f}cm({d.label})' for d in self.dimensions]
        return f"{self.size}: {' / '.join(parts)}"


@dataclass
class Recommendation:
    best: Optional[SizeFit]
    ranked: List[SizeFit] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        if self.best is None:
            return '맞는 사이즈를 찾지 못했습니다.'
        if not self.best.wearable:
            return (f'{self.best.size}이(가) 그나마 가깝지만 몸 치수보다 작습니다. '
                    f'더 큰 사이즈를 권합니다.')
        category = 'lower' if any(d.dimension == 'waist' for d in self.best.dimensions) else 'upper'
        return f'{self.best.size} 추천 — {overall_label(category, self.best)} 핏으로 입힙니다.'


def classify_ease(category: str, dimension: str, ease_cm: float) -> str:
    """여유분(cm)을 핏 라벨로 바꾼다."""
    bands = FIT_BANDS.get(category, {}).get(dimension)
    if not bands:
        return '기준없음'
    for low, high, label in bands:
        if low <= ease_cm < high:
            return label
    return '기준없음'


# 종합 핏 (2026-12-06): 점수에 들어간 항목의 (여유분 − 목표 여유)를 중요도로 가중평균해 부호를 살린다 (작으면 −, 크면 +).
# 주 부위(상의 가슴, 하의 허리)의 목표 여유를 더해 주 부위 여유분 단위로 환산하고, 주 부위 구간(FIT_BANDS)으로 판정한다.
# 주 부위가 몸보다 작으면 다른 항목과 관계없이 '작음' (총장이 길어 + 가 쌓여도 끼는 옷을 레귤러로 말하지 않게).
# 사이즈를 고르는 점수(거리)는 바꾸지 않는다. 화면의 사이즈별 핏과 큰 글씨 핏에만 쓴다.
MAIN_DIMENSION = {'upper': 'chest', 'lower': 'waist'}


def overall_bands(category: str) -> list:
    """종합 점수 구간. 주 부위 구간을 그 목표만큼 옮겨 0이 가운데가 되게 한다 (상의: −5, −2, +2, +7 / 하의: −3, −1, +2)."""
    main = MAIN_DIMENSION.get(category)
    target = IDEAL_EASE.get(category, {}).get(main, 0.0)
    return [(lo - target if abs(lo) < 90 else lo, hi - target if abs(hi) < 90 else hi, label)
            for lo, hi, label in FIT_BANDS.get(category, {}).get(main, [])]


def overall_ease(category: str, fit: 'SizeFit') -> Optional[float]:
    """종합 점수 = Σ 중요도 × (여유분 − 목표) ÷ Σ 중요도. 0이면 모든 항목이 목표, −는 작은 쪽, +는 큰 쪽.

    주 부위(가슴, 허리)가 점수에 없으면 None. 반올림하면 구간 경계에서 라벨이 바뀌므로 화면에서만 반올림한다.
    """
    main = MAIN_DIMENSION.get(category)
    scored = [d for d in fit.dimensions if d.ideal_ease is not None]
    if main is None or not any(d.dimension == main for d in scored):
        return None
    weights = [DIMENSION_WEIGHT.get(d.dimension, 0.5) for d in scored]
    return sum(w * (d.ease_cm - d.ideal_ease) for w, d in zip(weights, scored)) / sum(weights)


def overall_label(category: str, fit: 'SizeFit') -> str:
    """사이즈 하나의 종합 핏 라벨 (작음, 타이트, 레귤러, 루즈, 오버핏). 종합 점수를 종합 점수 구간에 넣는다."""
    main = next((d for d in fit.dimensions if d.dimension == MAIN_DIMENSION.get(category)), None)
    if main is None:
        return '기준없음'
    if not fit.wearable or main.ease_cm < 0:
        return '작음'
    value = overall_ease(category, fit)
    if value is None:
        label = classify_ease(category, main.dimension, main.ease_cm)
    else:
        label = next((lbl for lo, hi, lbl in overall_bands(category) if lo <= value < hi), '기준없음')
    return '타이트' if label == '작음' else label   # 주 부위가 맞으면 종합 점수가 낮아도 입을 수는 있다


def _rank_signed(category: str, fits: List['SizeFit']) -> List['SizeFit']:
    """사이즈 순위 (2026-12-06, 부호 있는 총점 기준).

    종합 점수(overall_ease: (여유분 − 목표) × 중요도를 부호 그대로 가중 평균)가
    0(모든 항목이 목표, 레귤러 구간 가운데)에 가장 가까운 사이즈가 1등이다.
    - 후보: 주 부위(가슴, 허리)가 몸보다 작지 않고, 총장이 목표보다 3cm 넘게 짧지 않은 사이즈.
      짧은 총장과 넓은 어깨가 서로 지워져 '레귤러'로 보이는 상쇄를 막는다. 후보가 없으면 입을 수 있는 것 전부.
    - 같은 거리면 거리 점수(score, 항목별 |여유분 − 목표|의 합)가 낮은 쪽.
    - 모든 사이즈가 작으면 예전처럼 거리 점수(작은 만큼 벌점)로 가장 덜 작은 사이즈.
    """
    main = MAIN_DIMENSION.get(category)
    target = IDEAL_EASE.get(category, {}).get(main)

    def short(f):
        return any(d.dimension == 'length' and d.ideal_ease is not None and d.ease_cm < -LENGTH_OK_CM
                   for d in f.dimensions)

    wearable = [f for f in fits if f.wearable]
    if not wearable or target is None:
        return sorted(fits, key=lambda f: (not f.wearable, f.score))
    ok = [f for f in wearable if not short(f)] or wearable
    ok_ids = {id(f) for f in ok}

    def gap(f):
        e = overall_ease(category, f)
        return abs(e) if e is not None else float('inf')   # 종합 점수가 0(모든 항목이 목표)에 가까울수록 앞

    first = sorted(ok, key=lambda f: (gap(f), f.score))
    rest = sorted((f for f in fits if id(f) not in ok_ids), key=lambda f: (not f.wearable, gap(f), f.score))
    return first + rest


def _length_scored(chart: 'SizeChart', length_reference: Optional[LengthReference]) -> bool:
    """총장을 점수에 넣는지. 상의는 목표(내 옷 또는 키 기준)가 있으면, 하의는 내 바지 총장을 넣었을 때만 (12/6)."""
    if length_reference is None:
        return False
    return chart.category == 'upper' or length_reference.user_target_cm is not None


def evaluate_size(chart: SizeChart, size: str, body_cm: Dict[str, float],
                  length_reference: Optional[LengthReference] = None) -> SizeFit:
    """한 사이즈에 대해 항목별 여유분과 점수를 계산한다."""
    row = chart.sizes[size]
    ideal = IDEAL_EASE.get(chart.category, {})

    dims: List[DimensionFit] = []
    score = 0.0
    wearable = True

    used = SIZE_DIMENSIONS.get(chart.category, ())
    items = dict(row)
    back_sleeve = items.pop('back_sleeve', None)
    if back_sleeve is not None:
        items['sleeve'] = back_sleeve  # 화장은 이미 목 뒤부터 잰 값이므로 어깨 절반을 더하지 않는다.
    for dimension, garment_cm in sorted(items.items()):
        if dimension == 'length':
            if not _length_scored(chart, length_reference):
                continue
            target = length_reference.target_cm
            margin = garment_cm - target
            dims.append(DimensionFit('length', garment_cm, target, round(margin, 1),
                                     length_reference.classify(garment_cm), 0.0))
            score += DIMENSION_WEIGHT['length'] * abs(margin)
            continue
        if dimension == 'sleeve' and body_cm.get('user_sleeve') is not None and 'sleeve' in used:
            # 내 옷 소매길이와 옷 대 옷으로 비교한다. 등중심~소매 치수표는 어깨너비 절반을 빼 소매길이로 바꾼다.
            if back_sleeve is not None:
                if row.get('shoulder') is None:
                    continue
                garment_cm = back_sleeve - row['shoulder'] / 2
            target = body_cm['user_sleeve']
            ease = garment_cm - target
            label = ('짧음' if ease < -USER_SLEEVE_SIMILAR_CM else
                     '김' if ease > USER_SLEEVE_SIMILAR_CM else '적당')
            dims.append(DimensionFit('sleeve', round(garment_cm, 2), target, round(ease, 1), label, 0.0))
            score += DIMENSION_WEIGHT['sleeve'] * abs(ease)
            continue
        if dimension not in used or dimension not in body_cm:
            continue  # 판정 항목이 아니거나 몸 치수를 모르는 항목은 뺀다
        body = body_cm[dimension]
        if dimension == 'sleeve':
            if back_sleeve is None:
                if row.get('shoulder') is None:
                    continue  # 래글런 등 어깨너비를 모르면 소매 기준점을 변환할 수 없다.
                garment_cm = row['shoulder'] / 2 + garment_cm
            elbow = body_cm.get('sleeve_elbow')
            if elbow is not None and garment_cm < (elbow + body) / 2:
                ease = garment_cm - elbow
                dims.append(DimensionFit('sleeve', garment_cm, elbow, round(ease, 1),
                                         next(label for low, high, label in SLEEVE_SHORT_BANDS if low <= ease < high)))
                continue  # 반팔 소매는 안내만 하고 추천 점수에는 넣지 않는다.
        ease = garment_cm - body
        dims.append(DimensionFit(
            dimension=dimension,
            garment_cm=garment_cm,
            body_cm=body,
            ease_cm=round(ease, 1),
            label=classify_ease(chart.category, dimension, ease),
            ideal_ease=ideal.get(dimension, 0.0),
        ))

        weight = DIMENSION_WEIGHT.get(dimension, 0.5)
        target = ideal.get(dimension, 0.0)
        penalty = abs(ease - target)
        if dimension in HARD_LIMIT_DIMENSIONS and ease < 0:
            penalty += abs(ease) * UNDERSIZE_PENALTY
            wearable = False
        score += weight * penalty

    return SizeFit(size=size, dimensions=dims, score=round(score, 2), wearable=wearable)


def recommend(chart: SizeChart, body_cm: Dict[str, float],
              length_reference: Optional[LengthReference] = None) -> Recommendation:
    """치수표 전체를 평가해 가장 잘 맞는 사이즈를 고른다."""
    notes: List[str] = []

    dims = size_dimensions(chart)
    incomplete_length = False
    if _length_scored(chart, length_reference) and 'length' in dims:
        # 누락된 사이즈가 총장 벌점을 받지 않아 유리해지는 것을 막는다.
        if not all(isinstance(row.get('length'), (int, float)) and
                   math.isfinite(row['length']) and row['length'] > 0 for row in chart.sizes.values()):
            length_reference = None
            incomplete_length = True
            notes.append('일부 사이즈의 총장이 없어 공정한 비교를 위해 모든 사이즈의 총장 점수를 제외했습니다.')
    usable = [d for d in dims if (d != 'length' and d in body_cm) or
              (d == 'length' and _length_scored(chart, length_reference))]
    if not usable:
        return Recommendation(best=None, ranked=[], notes=[
            '치수표와 몸 치수에 공통 항목이 없습니다. '
            f"치수표 항목: {', '.join(ko(d) for d in dims)} / 몸 치수 항목: {', '.join(ko(d) for d in sorted(body_cm))}"
        ])

    missing = [d for d in dims if d not in body_cm and d not in ESTIMATED_BODY_KEYS]
    if missing:
        notes.append(
            f"몸 치수를 몰라 판정에서 제외한 항목: {', '.join(ko(d) for d in missing)}"
        )
    if 'length' in usable and length_reference is not None and length_reference.user_target_cm is not None:
        notes.append(f'총장 목표: 직접 입력한 평소 {"바지" if chart.category == "lower" else "상의"} 총장 '
                     f'{length_reference.target_cm:g}cm. '
                     '총장에 표시한 값은 옷 총장 − 내 옷 총장으로, +는 내 옷보다 길고 −는 짧습니다. '
                     '±3cm 안이면 적당으로 봅니다.')
    elif 'length' in usable and length_reference is not None:
        notes.append(f'총장 목표: 키 {length_reference.height_cm:g}cm에 맞는 총장 {length_reference.target_cm:.1f}cm '
                     '(쇼핑몰 피팅 모델 조사의 스탠다드 기장 비율). '
                     '총장에 표시한 값은 옷 총장 − 목표 총장으로, +는 목표보다 길고 −는 짧습니다. '
                     '±3cm 안이면 적당으로 봅니다.')
        notes.append(f'총장은 시장조사 {LENGTH_RULES["sample_count"]}건에서 도출한 초기 기준이며 '
                     '소재·자세에 따른 실제 밑단 위치는 예측하지 않습니다. '
                     '평소 잘 맞는 상의의 총장을 넣으면 그 길이를 기준으로 비교합니다.')
    elif 'length' in dims:
        notes.append('총장은 점수에 넣지 않고 치수표 값을 그대로 보여 줍니다 (레귤러핏 옷 기준). '
                     + ('총장 비교를 원하면 키와 성별을 입력해 주세요.'
                        if chart.category == 'upper' and not incomplete_length else
                        '「치수를 알아요」에 평소 잘 맞는 바지 총장을 넣으면 총장도 비교해요.'
                        if chart.category == 'lower' and not incomplete_length else ''))

    # 반대 방향도 알려야 한다. 래글런 소매 상의처럼 치수표에 어깨너비가 아예
    # 없는 경우가 있는데, 사용자가 입력한 값이 조용히 버려지면
    # 왜 반영이 안 됐는지 알 수 없다.
    unused = [d for d in sorted(body_cm) if d not in dims and d not in ESTIMATED_BODY_KEYS]
    if 'sleeve' in dims and body_cm.get('user_sleeve') is not None:
        notes.append(f'소매: 직접 입력한 평소 상의 소매길이 {body_cm["user_sleeve"]:g}cm와 비교했습니다 '
                     '(+는 내 옷보다 길고 −는 짧음). 등중심~소매로 적힌 치수표는 어깨너비의 절반을 빼서 소매길이로 바꿨습니다.')
    elif 'sleeve' in dims and 'sleeve' in body_cm:
        notes.append('소매는 목 뒤~소매 끝(어깨너비 ÷ 2 + 소매길이, 또는 등중심~소매)과 '
                     '목 뒤~손목을 비교한 참고값입니다. 반팔은 팔꿈치 기준으로 표시하며 점수에는 넣지 않습니다.')
    if unused:
        notes.append(
            f"이 치수표에 없거나 사이즈 판정에 쓰지 않는 항목이라 사용하지 않았습니다: "
            f"{', '.join(ko(d) for d in unused)}"
        )

    fits = [evaluate_size(chart, size, body_cm, length_reference) for size in chart.sizes]
    ranked = _rank_signed(chart.category, fits)

    if not any(f.wearable for f in ranked):
        notes.append('모든 사이즈가 몸 치수보다 작습니다.')

    return Recommendation(best=ranked[0], ranked=ranked, notes=notes)
