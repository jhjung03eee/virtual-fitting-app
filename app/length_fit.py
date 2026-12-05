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
USER_SIMILAR_CM = 3.0  # 키를 모를 때: 내 옷 총장과 ±3cm 안이면 '비슷'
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

    def __post_init__(self):
        if self.user_target_cm is not None:
            if not math.isfinite(self.user_target_cm) or not 40 <= self.user_target_cm <= 100:
                raise ValueError('평소 입는 상의 총장은 40~100cm로 입력해 주세요.')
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
        return self.height_cm * LENGTH_RULES['sex'][self.sex]['target_ratios'][self.preference]

    def classify(self, garment_cm: float) -> str:
        if self.height_cm is None:
            # 키를 모르면 크롭·스탠다드·롱을 나눌 수 없어 내 옷보다 짧은지 긴지만 말한다.
            margin = garment_cm - self.user_target_cm
            return '짧음' if margin < -USER_SIMILAR_CM else ('김' if margin > USER_SIMILAR_CM else '비슷')
        low, high = LENGTH_RULES['sex'][self.sex]['cutoffs']
        # cm 경계를 직접 비교해 경계에서 나눗셈 반올림 오차가 생기지 않게 한다.
        if garment_cm < self.height_cm * low:
            return '크롭'
        return '스탠다드' if garment_cm < self.height_cm * high else '롱'


def make_length_reference(height_cm, sex, preference=DEFAULT_LENGTH_PREFERENCE,
                          user_length_cm=None) -> Optional[LengthReference]:
    """총장 목표. 내 옷 총장을 넣으면 그 값, 아니면 키·성별로 시장조사 목표. 둘 다 없으면 총장만 제외한다."""
    user = None if user_length_cm in (None, '', 0) else float(user_length_cm)
    if height_cm in (None, '', 0) or sex in (None, ''):
        return None if user is None else LengthReference(None, None, preference, user)
    sx = SEX_ALIASES.get(str(sex).strip().lower())
    return LengthReference(float(height_cm), sx, preference, user)
