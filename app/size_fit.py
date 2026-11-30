"""여유분 계산과 사이즈 추천 — 이 프로젝트의 핵심 기능.

옷 치수표(단면 기준)와 추정된 몸 치수를 비교해 사이즈별 여유분을 구하고,
어떤 사이즈가 어떤 핏이 되는지 판정한다.

**용어**: 한국 쇼핑몰 치수표는 대부분 '단면'(flat, 눕혀서 잰 폭)으로 표기한다.
가슴단면 50cm 는 가슴둘레 100cm 에 대응한다. 이 모듈은 전부 단면 기준으로 계산한다.

측정 정확도의 한계는 body_measure 쪽에 있고, 이 모듈은 순수 계산이라
mediapipe 없이도 동작한다(테스트 가능).
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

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
        'shoulder': [
            (-99.0, -1.5, '작음'),
            (-1.5, 1.5, '레귤러'),
            (1.5, 4.0, '루즈'),
            (4.0, 99.0, '오버핏'),
        ],
        # 총장 여유 = 옷 총장 − 몸통 길이(목뒤높이 − 샅높이). 0이면 밑단이 가랑이 높이, +면 그보다 아래.
        # 기준: 남 175cm, 70kg(몸통 약 70cm)이 레귤러로 입는 유니클로 크루넥 M(68cm)이 −2,
        #       실제로 입어 길어 보인 XL(74cm)이 +4 (F-31 실착). 짧고 긴 것은 취향이라 '작음' 같은 벌점은 주지 않는다.
        'length': [
            (-99.0, -6.0, '짧음'),
            (-6.0, 3.0, '레귤러'),
            (3.0, 7.0, '롱'),
            (7.0, 99.0, '아주 롱'),
        ],
        # 긴소매 여유 = (옷 어깨너비 ÷ 2 + 소매길이) − 몸의 목 뒤~손목. 0이면 소매 끝이 손목뼈, +면 손등 쪽으로 더 내려옴.
        # 셔츠는 손목뼈를 살짝 덮는 길이(+1~3)가 보통이다. 반소매는 SLEEVE_SHORT_BANDS(팔꿈치 기준)로 따로 본다.
        'sleeve': [
            (-99.0, -3.0, '짧음'),
            (-3.0, 5.0, '레귤러'),
            (5.0, 10.0, '롱'),
            (10.0, 99.0, '아주 롱'),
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

# 사이즈 판정에 쓰는 항목 (2026-10-26 결정). 치수표에 소매·엉덩이·허벅지·밑위가 있어도 쓰지 않는다.
# 상의 총장(F-42, 2026-11-30): 몸통 길이(목뒤높이 − 샅높이)를 알 때만 판정한다. 지금은 키·몸무게로
# 추정할 때(size_unknown)만 몸통 길이가 들어온다. 중요도가 낮아(0.3) 가슴·어깨가 비슷할 때 가르는 역할.
# 하의 총장은 몸에 대응하는 치수가 없어 치수표 값을 그대로 보여 준다(앱 결과 표).
# 상의 소매(F-43): 몸의 목 뒤~손목(sleeve), 목 뒤~팔꿈치(sleeve_elbow)를 알 때만 판정한다(지금은 추정할 때만).
#   옷 쪽은 어깨너비 ÷ 2 + 소매길이(드롭숄더도 같은 기준). 소매 끝이 팔꿈치와 손목의 중간보다 위면 반소매로 보고
#   팔꿈치 기준 위치만 알려 준다(점수에는 넣지 않음). 긴소매는 손목 기준으로 판정하고 중요도 0.3.
SIZE_DIMENSIONS = {
    'upper': ('length', 'shoulder', 'chest', 'sleeve'),
    'lower': ('length', 'waist'),
}
# 반소매일 때 소매 끝 위치 = (옷 어깨너비 ÷ 2 + 소매길이) − 몸의 목 뒤~팔꿈치. 음수면 팔꿈치 위
# 기준: 유니클로 크루넥(레귤러 반팔)이 남 175cm 에서 팔꿈치 약 13cm 위(위팔 중간), 무신사 오버핏 반팔이 약 5cm 위.
SLEEVE_SHORT_BANDS = [
    (-99.0, -18.0, '짧은 반팔'),
    (-18.0, -7.0, '반팔'),
    (-7.0, 1.0, '긴 반팔'),
    (1.0, 99.0, '팔꿈치 덮음'),
]
# 몸 치수 중 치수표 항목이 아니라 다른 항목 판정을 돕는 값 (안내 문구의 '쓰지 않은 항목'에서 뺀다)
AUX_BODY_KEYS = ('sleeve_elbow',)
# 줄자로 재지 않고 늘 추정만 하는 길이 항목 — 치수표에 없어도 '쓰지 않았다'고 알리지 않는다
ESTIMATED_BODY_KEYS = ('length', 'sleeve', 'sleeve_elbow')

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
    'upper': {'chest': 5.0, 'shoulder': 0.5, 'length': -1.0, 'sleeve': 2.0},
    'lower': {'waist': 3.0, 'length': 0.0},
}


def size_dimensions(chart) -> List[str]:
    """이 치수표에서 사이즈 판정에 쓰는 항목 (SIZE_DIMENSIONS ∩ 치수표 항목)."""
    used = SIZE_DIMENSIONS.get(chart.category, ())
    dims = [d for d in chart.dimensions() if d in used]
    if 'back_sleeve' in chart.dimensions() and 'sleeve' in used and 'sleeve' not in dims:
        dims.append('sleeve')        # 등중심~소매(유니클로)도 소매로 판정한다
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
        labels = {d.dimension: d.label for d in self.best.dimensions}
        main = labels.get('chest') or labels.get('waist') or '레귤러'
        return f'{self.best.size} 추천 — {main} 핏으로 입힙니다.'


def classify_ease(category: str, dimension: str, ease_cm: float) -> str:
    """여유분(cm)을 핏 라벨로 바꾼다."""
    bands = FIT_BANDS.get(category, {}).get(dimension)
    if not bands:
        return '기준없음'
    for low, high, label in bands:
        if low <= ease_cm < high:
            return label
    return '기준없음'


def evaluate_size(chart: SizeChart, size: str, body_cm: Dict[str, float]) -> SizeFit:
    """한 사이즈에 대해 항목별 여유분과 점수를 계산한다."""
    row = chart.sizes[size]
    ideal = IDEAL_EASE.get(chart.category, {})

    dims: List[DimensionFit] = []
    score = 0.0
    wearable = True

    used = SIZE_DIMENSIONS.get(chart.category, ())
    items = dict(row)
    back_sleeve = items.pop('back_sleeve', None)       # 등중심~소매: 이미 목 뒤부터 잰 값
    if back_sleeve is not None:
        items['sleeve'] = back_sleeve
    for dimension, garment_cm in sorted(items.items()):
        if dimension not in used or dimension not in body_cm:
            continue  # 판정 항목이 아니거나 몸 치수를 모르는 항목은 뺀다
        body = body_cm[dimension]
        weight = DIMENSION_WEIGHT.get(dimension, 0.5)
        if dimension == 'sleeve':
            if back_sleeve is None:
                if row.get('shoulder') is None:
                    continue  # 어깨너비가 없으면(래글런 등) 소매 끝 위치를 계산할 수 없다
                garment_cm = row['shoulder'] / 2 + garment_cm      # 목 뒤 가운데부터 소매 끝까지
            elbow = body_cm.get('sleeve_elbow')
            if elbow is not None and garment_cm < (elbow + body) / 2:
                body, ease = elbow, garment_cm - elbow              # 반소매: 팔꿈치 기준 위치만 알려 준다
                dims.append(DimensionFit('sleeve', garment_cm, body, round(ease, 1),
                                         next(lab for lo, hi, lab in SLEEVE_SHORT_BANDS if lo <= ease < hi)))
                continue
        ease = garment_cm - body
        dims.append(DimensionFit(
            dimension=dimension,
            garment_cm=garment_cm,
            body_cm=body,
            ease_cm=round(ease, 1),
            label=classify_ease(chart.category, dimension, ease),
        ))

        target = ideal.get(dimension, 0.0)
        penalty = abs(ease - target)
        if dimension in HARD_LIMIT_DIMENSIONS and ease < 0:
            penalty += abs(ease) * UNDERSIZE_PENALTY
            wearable = False
        score += weight * penalty

    return SizeFit(size=size, dimensions=dims, score=round(score, 2), wearable=wearable)


def recommend(chart: SizeChart, body_cm: Dict[str, float]) -> Recommendation:
    """치수표 전체를 평가해 가장 잘 맞는 사이즈를 고른다."""
    notes: List[str] = []

    dims = size_dimensions(chart)
    usable = [d for d in dims if d in body_cm]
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
    if 'length' in dims and 'length' in body_cm and 'length' in FIT_BANDS.get(chart.category, {}):
        notes.append('총장 = 옷 총장 − 목 뒤부터 가랑이까지 몸 길이. 0이면 밑단이 가랑이 높이, + 면 그보다 아래로 내려옵니다.')
    elif 'length' in dims:
        notes.append('총장은 점수에 넣지 않고 치수표 값을 그대로 보여 줍니다 (레귤러핏 옷 기준).')

    # 반대 방향도 알려야 한다. 래글런 소매 상의처럼 치수표에 어깨너비가 아예
    # 없는 경우가 있는데, 사용자가 입력한 값이 조용히 버려지면
    # 왜 반영이 안 됐는지 알 수 없다.
    unused = [d for d in sorted(body_cm) if d not in dims and d not in ESTIMATED_BODY_KEYS]
    if 'sleeve' in dims and 'sleeve' in body_cm:
        notes.append('소매 = 목 뒤부터 소매 끝(어깨너비 ÷ 2 + 소매길이, 또는 등중심~소매) − 목 뒤부터 손목까지 팔 길이. '
                     '반팔은 팔꿈치 기준으로, − 면 팔꿈치 위에서 끝납니다.')
    if unused:
        notes.append(
            f"이 치수표에 없거나 사이즈 판정에 쓰지 않는 항목이라 사용하지 않았습니다: "
            f"{', '.join(ko(d) for d in unused)}"
        )

    fits = [evaluate_size(chart, size, body_cm) for size in chart.sizes]
    # 입을 수 있는 것을 우선하고, 그 안에서 점수가 낮은 순
    ranked = sorted(fits, key=lambda f: (not f.wearable, f.score))

    if not any(f.wearable for f in ranked):
        notes.append('모든 사이즈가 몸 치수보다 작습니다.')

    return Recommendation(best=ranked[0], ranked=ranked, notes=notes)
