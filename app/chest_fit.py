"""선택형 시장조사 가슴 비교. 기존 추천 규칙을 기본값으로 유지한다."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from length_fit import SEX_ALIASES

RULE_PATH = Path(__file__).resolve().parents[1] / 'data/fit_rules/market_chest_20261205.json'
with RULE_PATH.open(encoding='utf-8') as _file:
    CHEST_RULES = json.load(_file)
CHEST_PREFERENCES = ('슬림핏', '레귤러', '오버핏')
DEFAULT_CHEST_PREFERENCE = CHEST_RULES['default_preference']


@dataclass(frozen=True)
class ChestReference:
    sex: str
    preference: str = DEFAULT_CHEST_PREFERENCE

    def __post_init__(self):
        if self.sex not in CHEST_RULES['sex']:
            raise ValueError('시장조사 가슴 기준을 비교하려면 성별을 선택해 주세요.')
        if self.preference not in CHEST_PREFERENCES:
            raise ValueError('실험 핏은 슬림핏·레귤러·오버핏 중 선택해 주세요.')

    @property
    def target_cm(self) -> float:
        return CHEST_RULES['sex'][self.sex]['target_ease_cm'][self.preference]

    @property
    def bands(self):
        a, b = CHEST_RULES['sex'][self.sex]['cutoffs_cm']
        return [(float('-inf'), 0., '작음'), (0., a, '슬림핏'),
                (a, b, '레귤러'), (b, float('inf'), '오버핏')]

    def classify(self, ease_cm: float) -> str:
        if not math.isfinite(ease_cm):
            raise ValueError('가슴 여유분이 유효한 숫자가 아닙니다.')
        if ease_cm < 0:
            return '작음'
        ease = round(ease_cm, 6)  # 입력 치수의 소수 경계에서 부동소수점 오차를 제거한다.
        return next(label for low, high, label in self.bands if low <= ease < high)


def make_chest_reference(enabled=False, sex=None, preference=DEFAULT_CHEST_PREFERENCE) -> Optional[ChestReference]:
    if not enabled:
        return None
    return ChestReference(SEX_ALIASES.get(str(sex).strip().lower()), preference)
