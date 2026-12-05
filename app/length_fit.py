"""시장조사 기반 상의 기장. 총장 마진은 옷 총장 − 선호 기장의 목표 총장(cm)."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

RULE_PATH = Path(__file__).resolve().parents[1] / 'data' / 'fit_rules' / 'market_length_20261205.json'
with RULE_PATH.open(encoding='utf-8') as _file:
    LENGTH_RULES = json.load(_file)

LENGTH_PREFERENCES = ('크롭', '스탠다드', '롱')
DEFAULT_LENGTH_PREFERENCE = LENGTH_RULES['default_preference']
SEX_ALIASES = {'남': 'm', '남자': 'm', 'm': 'm', 'male': 'm',
               '여': 'f', '여자': 'f', 'f': 'f', 'female': 'f'}


@dataclass(frozen=True)
class LengthReference:
    height_cm: float
    sex: str
    preference: str = DEFAULT_LENGTH_PREFERENCE

    def __post_init__(self):
        if self.sex not in LENGTH_RULES['sex']:
            raise ValueError('총장 비교를 위해 성별을 골라 주세요.')
        if not math.isfinite(self.height_cm) or not 120 <= self.height_cm <= 220:
            raise ValueError('총장 비교에 사용할 키는 120~220cm로 입력해 주세요.')
        if self.preference not in LENGTH_PREFERENCES:
            raise ValueError('원하는 기장은 크롭·스탠다드·롱 중에서 골라 주세요.')

    @property
    def target_cm(self) -> float:
        return self.height_cm * LENGTH_RULES['sex'][self.sex]['target_ratios'][self.preference]

    def classify(self, garment_cm: float) -> str:
        low, high = LENGTH_RULES['sex'][self.sex]['cutoffs']
        # cm 경계를 직접 비교해 경계에서 나눗셈 반올림 오차가 생기지 않게 한다.
        if garment_cm < self.height_cm * low:
            return '크롭'
        return '스탠다드' if garment_cm < self.height_cm * high else '롱'


def make_length_reference(height_cm, sex, preference=DEFAULT_LENGTH_PREFERENCE) -> Optional[LengthReference]:
    """키·성별 미입력 시 총장만 제외한다. 몸무게·나이는 필요하지 않다."""
    if height_cm in (None, '', 0) or sex in (None, ''):
        return None
    sx = SEX_ALIASES.get(str(sex).strip().lower())
    return LengthReference(float(height_cm), sx, preference)
