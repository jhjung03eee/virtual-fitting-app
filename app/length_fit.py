"""상의 총장 목표. 총장 마진은 옷 총장 − 목표 총장(cm).

목표 총장 (2026-12-07): 내 옷 총장을 넣으면 그 값. 없으면 사이즈코리아 몸통 길이(목뒤높이 − 샅높이)를
키, 몸무게로 추정하고 시장조사 '스탠다드' 보정값을 더한다 (data/fit_rules/length_from_torso_20261207.json).
가슴, 어깨, 팔 길이와 같이 총장도 사이즈코리아 추정으로 통일한다.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_DATA = Path(__file__).resolve().parents[1] / 'data'
RULE_PATH = _DATA / 'fit_rules' / 'market_length_20261205.json'
with RULE_PATH.open(encoding='utf-8') as _file:
    LENGTH_RULES = json.load(_file)
with (_DATA / 'fit_rules' / 'length_from_torso_20261207.json').open(encoding='utf-8') as _file:
    TORSO_RULES = json.load(_file)
with (_DATA / 'body_models' / 'sizekorea8_2020.json').open(encoding='utf-8') as _file:
    _TORSO_MODEL = {sx: v['parts']['length'] for sx, v in json.load(_file)['sex'].items()}


def torso_length_cm(sex: str, height_cm: float, weight_kg: Optional[float] = None) -> float:
    """사이즈코리아 몸통 길이(목뒤높이 − 샅높이) 추정. 몸무게를 모르면 사이즈코리아 키 → 몸무게 식으로 채운다."""
    if weight_kg is None:
        w = TORSO_RULES['weight_from_height'][sex]
        weight_kg = w['a'] + w['b_height'] * height_cm
    c = _TORSO_MODEL[sex]
    return c['a'] + c['b_height'] * height_cm + c['c_weight'] * weight_kg

LENGTH_PREFERENCES = ('크롭', '스탠다드', '롱')
LENGTH_OK_CM = 3.0  # 목표 총장과 ±3cm 안이면 '적당' (2026-12-06부터 키 비율 라벨 대신 cm 구간)
DEFAULT_LENGTH_PREFERENCE = LENGTH_RULES['default_preference']
SEX_ALIASES = {'남': 'm', '남자': 'm', 'm': 'm', 'male': 'm',
               '여': 'f', '여자': 'f', 'f': 'f', 'female': 'f'}


@dataclass(frozen=True)
class LengthReference:
    height_cm: Optional[float]
    sex: Optional[str]
    preference: str = DEFAULT_LENGTH_PREFERENCE
    # 평소 잘 맞는 상의의 총장을 사용자가 직접 넣으면 시장조사 목표 대신 이 값을 목표로 쓴다 (2026-12-05).
    user_target_cm: Optional[float] = None
    weight_kg: Optional[float] = None   # 몸통 길이 추정용 (없으면 키로 채움, 12/7)

    def __post_init__(self):
        if self.user_target_cm is not None:
            if not math.isfinite(self.user_target_cm) or not 40 <= self.user_target_cm <= 130:
                raise ValueError('평소 입는 옷 총장은 40~130cm로 입력해 주세요 (바지 포함).')
            if self.height_cm is None:
                return  # 키·성별 없이 내 옷 총장만으로 비교한다.
        if self.sex not in LENGTH_RULES['sex']:
            raise ValueError('총장 비교를 위해 성별을 골라 주세요.')
        if not math.isfinite(self.height_cm) or not 120 <= self.height_cm <= 220:
            raise ValueError('총장 비교에 사용할 키는 120~220cm로 입력해 주세요.')
        if self.preference not in LENGTH_PREFERENCES:
            raise ValueError('원하는 기장은 크롭·스탠다드·롱 중에서 골라 주세요.')

    @property
    def target_cm(self) -> float:
        if self.user_target_cm is not None:
            return self.user_target_cm
        return torso_length_cm(self.sex, self.height_cm, self.weight_kg) + TORSO_RULES['offset_cm'][self.sex]

    def classify(self, garment_cm: float) -> str:
        """목표 총장(내 옷 총장, 없으면 키 기준)과의 차이로 짧음, 적당, 김. 가슴처럼 cm 구간으로 판정한다."""
        margin = garment_cm - self.target_cm
        return '짧음' if margin < -LENGTH_OK_CM else ('김' if margin > LENGTH_OK_CM else '적당')


def make_length_reference(height_cm, sex, preference=DEFAULT_LENGTH_PREFERENCE,
                          user_length_cm=None, weight_kg=None) -> Optional[LengthReference]:
    """총장 목표. 내 옷 총장을 넣으면 그 값, 아니면 사이즈코리아 몸통 길이 + 보정. 키, 성별도 없으면 총장만 제외한다."""
    user = None if user_length_cm in (None, '', 0) else float(user_length_cm)
    if height_cm in (None, '', 0) or sex in (None, ''):
        return None if user is None else LengthReference(None, None, preference, user)
    sx = SEX_ALIASES.get(str(sex).strip().lower())
    w = None if weight_kg in (None, '', 0) else float(weight_kg)
    return LengthReference(float(height_cm), sx, preference, user, w)
