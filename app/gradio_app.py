"""가상 피팅 웹 데모. 합성 엔진은 FASHN VTON v1.5 (app/fashn_core.py).

기본 파이썬(3.10 이상)에서 실행 — CatVTON용 3.9 venv가 아니다:
    python app/gradio_app.py
FASHN 저장소·가중치 위치는 app/paths.py (FASHN_REPO, FASHN_WEIGHTS 환경변수로 바꿀 수 있음).
화면 스타일은 app/ui_style.py (FITCHECK_THEME 환경변수로 후보를 바꿔 볼 수 있음).
"""
import html
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
import gradio_client.utils as _gcu

# --- gradio_client 버그 우회 ---------------------------------------------
# pydantic이 만든 JSON 스키마에는 `additionalProperties: true` 처럼 값이 dict가 아니라
# bool인 경우가 있는데, gradio_client가 이를 dict로 가정하고 `"const" in schema` 를 해서
#   TypeError: argument of type 'bool' is not iterable
# 로 터진다. gradio의 메인 라우트가 show_api 설정과 무관하게 api_info()를 호출하므로
# 페이지 자체가 안 열린다. bool 스키마를 Any로 처리하도록 감싼다.
_orig_json_schema_to_python_type = _gcu._json_schema_to_python_type
_orig_get_type = _gcu.get_type


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return 'Any'
    return _orig_json_schema_to_python_type(schema, defs)


def _safe_get_type(schema):
    if not isinstance(schema, dict):
        return 'Any'
    return _orig_get_type(schema)


_gcu._json_schema_to_python_type = _safe_json_schema_to_python_type
_gcu.get_type = _safe_get_type
# -------------------------------------------------------------------------

from fashn_core import (try_on, load_models, warmup, CATEGORY_BY_CLOTH_TYPE,
                        DEFAULT_STEPS, DEFAULT_GUIDANCE, DEFAULT_SEED)
from body_profile import BodyProfile
from chart_ocr import prepare_readers, read_chart_image as read_chart_with_ocr
from chart_upload import ChartReadError, chart_from_text, chart_to_json, read_chart_image as read_chart_with_api, save_chart
from garment_check import check_garment
from mobile_capture import MobileCaptureUI
from photo_check import check_photo, inspect_photo
from restore_original import restore_original
from size_fit import FIT_BANDS, SizeChart, check_user_sleeve, ko, overall_bands, overall_ease, overall_label, recommend
from length_fit import make_length_reference
from size_preview import PreviewError, make_previews
from size_unknown import recommend_unknown, size_input_mode
from ui_style import HEADER_HTML, STYLE, section

# 이너·아우터는 FASHN에서 상의와 같은 처리라(fashn_core.CATEGORY_BY_CLOTH_TYPE) 화면에서는 뺐다
CLOTH_LABELS = {
    '상의': 'upper',
    '하의': 'lower',
    '원피스': 'overall',
}


CHART_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'data', 'size_charts')
PHOTO_UPLOAD_GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  'assets', 'photo_upload_guide.png')


def load_chart(filename):
    with open(os.path.join(CHART_DIR, filename), encoding='utf-8') as f:
        return SizeChart.from_dict(json.load(f))


def list_charts(category=None):
    """치수표 목록. category를 주면 그 부위의 치수표만 돌려준다.

    상의를 입히면서 하의 치수표를 고르면 공통 항목이 없어 추천이 안 나온다.
    선택 자체를 막는 게 낫다.
    """
    if not os.path.isdir(CHART_DIR):
        return []
    files = sorted(f for f in os.listdir(CHART_DIR) if f.endswith('.json'))
    if category is None:
        return files
    out = []
    for f in files:
        try:
            if load_chart(f).category == category:
                out.append(f)
        except Exception:
            continue
    return out


def charts_for_cloth(cloth_label):
    """옷 종류 라디오 선택에 맞는 치수표로 드롭다운을 갱신한다."""
    cloth_type = CLOTH_LABELS.get(cloth_label, 'upper')
    category = 'lower' if cloth_type == 'lower' else 'upper'
    files = list_charts(category)
    return gr.update(choices=files, value=files[0] if files else None)


def _rich(text):
    """안내 문구의 **굵게** 만 HTML로 바꾼다. 나머지는 이스케이프."""
    return re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', html.escape(text))


def _note(level, lines, elapsed=None):
    """검사 결과 안내 상자. level: ok · warn · err · hint. elapsed(초)를 주면 오른쪽 위에 '검사 3.0s'."""
    body = ''.join(f'<p>{_rich(line)}</p>' for line in lines)
    took = f'<span class="fc-note__time">검사 {secs(elapsed)}</span>' if elapsed is not None else ''
    return f'<div class="fc-note fc-note--{level}">{took}{body}</div>'


def _recommend(chart_file, height, shoulder, chest, waist, sex=None,
               user_length=None, user_sleeve=None):
    """(치수표, 추천, None) 또는 (None, None, (제목, [문구]))."""
    if not chart_file:
        return None, None, (None, ['치수표가 없어 사이즈 추천을 건너뜁니다.'])
    try:
        profile = BodyProfile.from_inputs(
            height_cm=height, shoulder_cm=shoulder, chest_circumference_cm=chest,
            waist_circumference_cm=waist,
        )
    except ValueError as e:
        return None, None, ('사이즈 추천 불가', [str(e)])

    problems = profile.validate()
    if problems:
        return None, None, ('입력값을 확인해주세요', problems)

    body = profile.to_chart_dimensions()
    if not body:
        return None, None, (None, ['신체 치수를 하나 이상 입력하면 사이즈를 추천합니다.'])

    chart = load_chart(chart_file)
    try:
        # 하의는 몸으로 정한 목표가 없어(상의만 사이즈코리아 몸통 길이) 내 바지 총장을 넣었을 때만 비교한다 (12/6)
        reference = (make_length_reference(height, sex, user_length_cm=user_length) if chart.category == 'upper'
                     else make_length_reference(None, None, user_length_cm=user_length))
        if chart.category == 'upper' and user_sleeve not in (None, '', 0):
            body['user_sleeve'] = check_user_sleeve(user_sleeve)
    except ValueError as e:
        return None, None, ('입력값을 확인해주세요', [str(e)])
    rec = recommend(chart, body, reference)
    if rec.best is None and not set(chart.dimensions()) & set(body):
        return None, None, ('사이즈 추천 불가', [
            f'{chart.name}({chart.category})와 입력한 치수가 맞지 않습니다. '
            '옷 종류에 맞는 치수표를 선택했는지 확인해주세요.'])
    if rec.best is None:
        return None, None, ('사이즈 추천 불가', [' '.join(rec.notes)])
    return chart, rec, None


# 여유분 판정(size_fit.FIT_BANDS 라벨) → 표의 색 점
FIT_TONE = {'작음': 'err', '타이트': 'warn', '레귤러': 'ok', '루즈': 'mute', '오버핏': 'mute',
            '적당': 'ok', '김': 'mute', '짧음': 'warn', '아주 김': 'mute',
            '짧은 반팔': 'mute', '반팔': 'ok', '긴 반팔': 'ok', '팔꿈치 덮음': 'mute'}
# 핏 스케일에 쓰는 주 부위 (상의 가슴, 하의 허리)
SCALE_DIMENSION = {'upper': 'chest', 'lower': 'waist'}


SHORT_KO = {'chest': '가슴', 'shoulder': '어깨', 'length': '총장', 'sleeve': '소매', 'waist': '허리'}


def scored_names(ranked) -> list:
    """종합 핏에 들어간 항목 이름 (점수에 쓴 항목, 표시 순서 고정)."""
    used = {d.dimension for fit in ranked for d in fit.dimensions if d.ideal_ease is not None}
    return [SHORT_KO[k] for k in ('chest', 'shoulder', 'waist', 'length', 'sleeve') if k in used]


def fit_help_html(ranked) -> str:
    names = scored_names(ranked)
    which = f' ({", ".join(names)} 종합)' if len(names) > 1 else ''
    return ('<p class="fc-help" style="margin:0 0 6px">'
            f'사이즈마다 이런 핏이 돼요{which}. 검은 칸이 추천 사이즈이고, '
            '더 붙게 또는 넉넉하게 입고 싶으면 옆 사이즈를 고르세요.</p>')


def scale_caption(category, ranked) -> str:
    names = scored_names(ranked)
    main = SHORT_KO.get(SCALE_DIMENSION.get(category), '')
    which = ', '.join(names) if len(names) > 1 else main
    return f'{which} 종합 점수 (0 = 모든 항목이 목표, −는 작은 쪽, +는 큰 쪽)'


def fit_chips_html(chart, by_size, best) -> str:
    """사이즈마다 어떤 핏이 되는지 (2026-12-05). 레귤러만 고르게 하지 않고 루즈·오버핏도 사용자가 고르게 한다.

    핏은 점수에 들어간 항목을 모두 본 종합 핏 (size_fit.overall_label, 2026-12-06). 검게 칠한 칸은 레귤러 핏 기준 추천.
    """
    out = []
    for size in chart.sizes:
        fit = by_size[size]
        label = overall_label(chart.category, fit)
        label = '작아요' if label == '작음' else ('' if label == '기준없음' else f'{label} 핏')
        out.append(f'<span class="fc-chip{" is-pick" if size == best.size else ""}'
                   f'{"" if fit.wearable else " is-no"}">{html.escape(size)}'
                   f'<small class="fc-chip__fit">{html.escape(label)}</small></span>')
    return ''.join(out)


def fit_scale_html(category, ranked, best_size) -> str:
    """핏 스케일 (디자인 시안 5번): 여유분 축 위에 사이즈를 점으로 찍는다. 레귤러 구간만 검게.

    숫자를 읽지 않아도 위치로 판단하게 하는 그림. 점 위치는 종합 점수 (size_fit.overall_ease, 0이 가운데),
    구간은 종합 점수 구간 (size_fit.overall_bands, 12/6).
    """
    bands = overall_bands(category)
    points = [(fit.size, e) for fit in ranked if (e := overall_ease(category, fit)) is not None]
    if not bands or not points:
        return ''
    edges = [v for low, high, _ in bands for v in (low, high) if abs(v) < 90]   # ±99 는 끝없는 구간
    eases = [e for _, e in points]
    lo, hi = min(edges + eases) - 2, max(edges + eases) + 2
    pos = lambda v: 100.0 * (min(max(v, lo), hi) - lo) / (hi - lo)   # noqa: E731
    segs, labels = [], []
    for low, high, label in bands:
        a, b = pos(max(low, lo)), pos(min(high, hi))
        if b <= a:
            continue
        segs.append(f'<span class="fc-scale__seg{" is-regular" if label == "레귤러" else ""}" '
                    f'style="left:{a:.1f}%;width:{b - a:.1f}%"></span>')
        rng = (f'~{high:+g}' if abs(low) >= 90 else f'{low:+g}~' if abs(high) >= 90 else f'{low:+g}~{high:+g}')
        labels.append(f'<span class="fc-scale__band{" is-regular" if label == "레귤러" else ""}" '
                      f'style="left:{(a + b) / 2:.1f}%">{html.escape(label)} {rng.replace("-", "−")}</span>')
    order = {s: i for i, (s, _) in enumerate(points)}
    dots = ''.join(
        f'<span class="fc-scale__dot{" is-pick" if s == best_size else ""}" style="left:{pos(e):.1f}%" '
        f'title="{html.escape(s)} 종합 점수 {e:+.2f}"><i>{html.escape(s)} {e:+.1f}</i></span>'
        for s, e in sorted(points, key=lambda p: order[p[0]]))
    return (f'<div class="fc-scale"><div class="fc-scale__head"><b>FIT SCALE</b>'
            f'<span>{html.escape(scale_caption(category, ranked))}</span></div>'
            f'<div class="fc-scale__track">{"".join(segs)}{dots}</div>'
            f'<div class="fc-scale__bands">{"".join(labels)}</div></div>')


def size_advice(chart_file, height, shoulder, chest, waist, sex=None,
                user_length=None, user_sleeve=None) -> str:
    """입력한 신체 치수와 옷 치수표를 비교해 사이즈 추천 카드(HTML)를 만든다."""
    chart, rec, error = _recommend(chart_file, height, shoulder, chest, waist, sex, user_length, user_sleeve)
    head = '<p class="fc-eyebrow">Size</p>'
    if error:
        title, lines = error
        title_html = f'<h3 class="fc-size__title">{html.escape(title)}</h3>' if title else ''
        return (f'<div class="fc-size">{head}{title_html}'
                + ''.join(f'<p class="fc-size__msg">{html.escape(line)}</p>' for line in lines) + '</div>')

    best = rec.best
    by_size = {fit.size: fit for fit in rec.ranked}
    if best.wearable:
        verdict = f'{overall_label(chart.category, best)} 핏'
    else:
        verdict = '모든 사이즈가 몸보다 작아요'
    chips = fit_chips_html(chart, by_size, best)

    dims = [d.dimension for d in best.dimensions]
    has_length = 'length' not in dims and any('length' in row for row in chart.sizes.values())
    header = ''.join(f'<th>{ko(d)}</th>' for d in dims) + ('<th>총장</th>' if has_length else '')
    rows = []
    for size in chart.sizes:
        fit = by_size[size]
        cells = ''.join(
            f'<td>{d.ease_cm:+.1f}<span class="fc-tone tone-{FIT_TONE.get(d.label, "mute")}">'
            f'{html.escape(d.label)}</span></td>' for d in fit.dimensions)
        if has_length:
            length = chart.sizes[size].get('length')
            cells += f'<td>{length:g}</td>' if length is not None else '<td>-</td>'
        pick = ' class="is-pick"' if size == best.size else ''
        rows.append(f'<tr{pick}><td class="fc-size__name">{html.escape(size)}</td>{cells}</tr>')
    notes = ''.join(f'<li>{html.escape(note)}</li>' for note in rec.notes)
    return (
        f'<div class="fc-size">{head}'
        f'<div class="fc-size__head"><span class="fc-size__big">{html.escape(best.size)}</span>'
        f'<span class="fc-size__verdict{"" if best.wearable else " is-no"}">{verdict}</span></div>'
        f'<p class="fc-size__src">{html.escape(chart.name)} · 레귤러핏 옷 기준</p>'
        f'{fit_help_html(rec.ranked)}'
        f'<div class="fc-chips">{chips}</div>'
        f'{fit_scale_html(chart.category, rec.ranked, best.size)}'
        f'<table class="fc-table"><thead><tr><th>사이즈</th>{header}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        '<p class="fc-size__legend">가슴·어깨·허리: 옷 치수 − 몸 치수 (cm). +는 여유, −는 옷이 작음.'
        + (' 총장: 옷 총장 − 목표 총장 (cm, 입력한 내 옷 총장, 없으면 사이즈코리아 몸통 길이로 정한 목표). ±3cm 안이면 적당. +는 목표보다 길고 −는 짧음.' if 'length' in dims else '')
        + '</p>'
        f'<ul class="fc-size__notes">{notes}</ul></div>'
    )


# 섹션 제목 줄 (번호 → 제목, 안내). 오른쪽 끝에 그 단계에 걸린 시간을 배지로 붙인다
SECTIONS = {
    '01': ('내 사진', '정면 · 전신 · 3:4 세로 사진'),
    '02': ('옷', '배경이 깔끔한 상품 사진일수록 좋아요'),
    '03': ('내 치수', '알면 줄자로 잰 값, 모르면 키와 몸무게만'),
    '04': ('피팅 결과', '합성 한 장 약 50초'),
}


def secs(seconds):
    """걸린 시간 표기: <0.01s · 0.03s · 2.1s · 52s"""
    if seconds < 0.01:
        return '<0.01s'
    if seconds < 1:
        return f'{seconds:.2f}s'
    return f'{seconds:.1f}s' if seconds < 10 else f'{seconds:.0f}s'


def sec(num, seconds=None):
    title, hint = SECTIONS[num]
    return section(num, title, hint, secs(seconds) if seconds is not None else None)


def auto_size_advice(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
                     user_length=None, user_sleeve=None) -> str:
    """입력 치수가 충분하면 그대로 추천하고, 모자라면 키·몸무게(·나이) 추정으로 추천한다."""
    if not chart_file:
        return size_advice(chart_file, height, shoulder, chest, waist, sex, user_length, user_sleeve)
    if unknown_height not in (None, '', 0):
        height = unknown_height
    measured = {'shoulder_cm': shoulder, 'chest_circumference_cm': chest, 'waist_circumference_cm': waist}
    mode = size_input_mode(load_chart(chart_file).category, sex, height, weight, measured)
    if mode == 'estimate':
        return size_unknown_advice(chart_file, height, sex, weight, age, shoulder, chest, waist, user_length, user_sleeve)
    if mode == 'missing':
        return ('<div class="fc-size"><p class="fc-eyebrow">Size</p>'
                '<h3 class="fc-size__title">입력값을 확인해주세요</h3>'
                '<p class="fc-size__msg">치수를 모르면 성별 · 키 · 몸무게를 넣어 주세요. 치수를 추정해 추천해 드려요.</p></div>')
    return size_advice(chart_file, height, shoulder, chest, waist, sex, user_length, user_sleeve)


def size_only(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
              user_length=None, user_sleeve=None):
    """합성 없이 사이즈 추천만 바로 보여준다 (합성은 한 장에 약 50초)."""
    start = time.perf_counter()
    advice = auto_size_advice(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist, user_length, user_sleeve)
    return advice, sec('03', time.perf_counter() - start)


def _chart_result(chart, problems, cloth_label):
    """검사한 치수표를 저장하고 (안내, 드롭다운, JSON, 파일)을 돌려준다. 쓸 수 없으면 드롭다운을 그대로 둔다."""
    if chart is None:
        return _note('err', problems or ['치수표를 읽지 못했습니다.']), gr.update(), gr.update(), None
    filename = save_chart(chart, CHART_DIR)
    cloth_type = CLOTH_LABELS.get(cloth_label, 'upper')
    current = 'lower' if cloth_type == 'lower' else 'upper'
    choices = list_charts(current)
    lines = [f'**{chart.name}** 치수표를 저장했어요. 사이즈 {len(chart.sizes)}개 · 숫자가 사진과 같은지 확인해 주세요.']
    level = 'ok'
    if chart.category != current:
        choices.append(filename)
        lines.append(f'이 치수표는 {"하의" if chart.category == "lower" else "상의"}인데 옷 종류는 {cloth_label}로 선택돼 있어요.')
        level = 'warn'
    if problems:
        lines += problems
        level = 'warn'
    return (_note(level, lines), gr.update(choices=choices, value=filename), chart_to_json(chart),
            os.path.join(CHART_DIR, filename))


def read_chart_photo(image, cloth_label):
    """치수표 사진을 올리면 자동으로 읽어 JSON 파일로 저장하고 드롭다운에서 고른다."""
    if image is None:
        return '', gr.update(), gr.update(), None
    # 기본은 비용이 없는 OCR. Claude API는 CHART_READER=claude 로 명시했을 때만 쓴다
    reader = read_chart_with_api if os.environ.get('CHART_READER') == 'claude' else read_chart_with_ocr
    try:
        chart, problems = reader(image)
    except ChartReadError as error:
        return _note('err', [str(error)]), gr.update(), gr.update(), None
    return _chart_result(chart, problems, cloth_label)


def save_chart_text(text, cloth_label):
    """고치거나 직접 넣은 JSON을 다시 검사해 새 파일로 저장한다."""
    chart, problems = chart_from_text(text)
    return _chart_result(chart, problems, cloth_label)


# ---- 치수를 몰라요: 키·몸무게 → 예측 치수 → 알아요와 같은 계산 + 경계 여부 (app/size_unknown.py, PLAN.md F-37) ----
# 위의 size_advice 와 같은 카드 모양. 확률은 숫자 대신 '확실 / 경계' 한 줄로, 막대는 접힌 '추정 근거' 안에 둔다.
def size_unknown_advice(chart_file, height, sex, weight, age, shoulder, chest, waist,
                        user_length=None, user_sleeve=None) -> str:
    with_age = age not in (None, '', 0)
    head = f'<p class="fc-eyebrow">Size · 키·몸무게{"·나이" if with_age else ""}로 추정한 치수로 추천</p>'

    def fail(title, lines):
        return (f'<div class="fc-size">{head}<h3 class="fc-size__title">{html.escape(title)}</h3>'
                + ''.join(f'<p class="fc-size__msg">{html.escape(line)}</p>' for line in lines) + '</div>')

    if not chart_file:
        return fail('사이즈 추천 불가', ['치수표가 없어 사이즈 추천을 건너뜁니다.'])
    if height in (None, '', 0) or weight in (None, '', 0) or not sex:
        return fail('입력값을 확인해주세요', ['성별 · 키 · 몸무게를 모두 넣어 주세요.'])
    chart = load_chart(chart_file)
    measured = {'shoulder_cm': shoulder, 'chest_circumference_cm': chest, 'waist_circumference_cm': waist}
    try:
        u = recommend_unknown(chart, sex, float(height), float(weight), measured=measured,
                              age=float(age) if with_age else None, user_length_cm=user_length,
                              user_sleeve_cm=user_sleeve)
    except ValueError as e:
        return fail('입력값을 확인해주세요', [str(e)])
    rec = u.recommendation
    if rec.best is None:
        return fail('사이즈 추천 불가', [' '.join(rec.notes)])

    best, probs = rec.best, u.probabilities
    by_size = {fit.size: fit for fit in rec.ranked}
    verdict = f'{overall_label(chart.category, best)} 핏' if best.wearable else '모든 사이즈가 몸보다 작아요'
    chips = fit_chips_html(chart, by_size, best)
    bars = ''.join(
        '<div style="display:grid;grid-template-columns:52px 1fr 56px;gap:10px;align-items:center;font-size:17px;'
        f'{"font-weight:700" if size == best.size else "opacity:.75"}">'
        f'<span>{html.escape(size)}</span>'
        '<span style="height:14px;border-radius:7px;overflow:hidden;background:rgba(127,127,127,.22);display:block">'
        f'<span style="display:block;height:100%;width:{probs[size] * 100:.0f}%;background:{"var(--fc-point)" if size == best.size else "var(--fc-line)"}"></span></span>'
        f'<span>{probs[size] * 100:.0f}%</span></div>'
        for size in chart.sizes)
    dims = [d.dimension for d in best.dimensions]
    has_length = 'length' not in dims and any('length' in row for row in chart.sizes.values())
    header = ''.join(f'<th>{ko(d)}</th>' for d in dims) + ('<th>총장</th>' if has_length else '')
    rows = []
    for size in chart.sizes:
        cells = ''.join(
            f'<td>{d.ease_cm:+.1f}<span class="fc-tone tone-{FIT_TONE.get(d.label, "mute")}">'
            f'{html.escape(d.label)}</span></td>' for d in by_size[size].dimensions)
        if has_length:
            length = chart.sizes[size].get('length')
            cells += f'<td>{length:g}</td>' if length is not None else '<td>-</td>'
        pick = ' class="is-pick"' if size == best.size else ''
        rows.append(f'<tr{pick}><td class="fc-size__name">{html.escape(size)}</td>{cells}</tr>')
    notes = [f'입력: {sex} · 키 {float(height):g}cm · 몸무게 {float(weight):g}kg'
             + (f' · 나이 {float(age):g}세' if with_age else ' · 나이 미입력'),
             f'예측한 치수: {" · ".join(u.prediction.sources)} (사이즈코리아 8차 회귀, Bartol 외 2022 방식)',
             '추정한 치수를 그대로 넣어 「치수를 알아요」와 같은 규칙으로 사이즈를 골랐어요.',
             f'같은 키와 몸무게라도 사람마다 치수가 달라서, 그 차이를 반영한 가상의 {u.samples}명으로 '
             '이 추천이 흔들리는지(경계인지)만 따로 확인해요.']
    if not with_age and chart.category == 'lower':
        notes.append('나이를 넣으면 허리 예측이 더 정확해져요 (사이즈코리아 검증에서 허리 오차 약 17% 감소).')
    notes += rec.notes
    # 확률 숫자 대신 '확실 / 경계' 한 줄로 보여 준다 (치수를 알아요 카드와 같은 모양). 경계 판단은 그대로 CONFIDENT(60%).
    # 경계면 1·2등 중 작은 쪽은 딱 맞게, 큰 쪽은 넉넉하게 (F-41). 추천 사이즈는 바꾸지 않는다
    part = '허리둘레' if chart.category == 'lower' else '가슴둘레'
    second = u.runner_up
    if u.confident or second is None:
        status = '키와 몸무게로 추정한 치수예요. 비슷한 체형이면 대부분 이 사이즈가 맞아요.'
    else:
        order = list(chart.sizes)
        small, large = sorted((best.size, second), key=order.index)
        status = (f'{small}와 {large} 사이 경계예요. 딱 맞게 입으려면 {small}, 넉넉하게 입으려면 {large}. '
                  f'줄자로 {part}만 재서 넣으면 더 정확해져요.')
    return (
        f'<div class="fc-size fc-unknown-card">{head}'
        f'<div class="fc-size__head"><span class="fc-size__big">{html.escape(best.size)}</span>'
        f'<span class="fc-size__verdict{"" if best.wearable else " is-no"}">{verdict}</span></div>'
        f'<p class="fc-unknown-prob{"" if u.confident else " is-edge"}">{html.escape(status)}</p>'
        f'<p class="fc-size__src">{html.escape(chart.name)} · 레귤러핏 옷 기준 · 예측 치수 기준</p>'
        f'{fit_help_html(rec.ranked)}'
        f'<div class="fc-chips">{chips}</div>'
        f'{fit_scale_html(chart.category, rec.ranked, best.size)}'
        '<details class="fc-unknown-more" style="margin:8px 0 14px"><summary>추정 근거: 사이즈별로 뽑힌 비율</summary>'
        f'<div class="fc-unknown-bars" style="display:grid;gap:8px;margin-top:8px">{bars}</div></details>'
        f'<table class="fc-table"><thead><tr><th>사이즈</th>{header}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        '<p class="fc-size__legend">가슴·어깨·허리: 옷 치수 − 몸 치수 (cm). +는 여유, −는 옷이 작음'
        + ('. 총장은 옷 총장 − 목표 총장 (cm, 입력한 내 옷 총장, 없으면 사이즈코리아 몸통 길이로 정한 목표). ±3cm 안이면 적당. +는 목표보다 길고 −는 짧음' if 'length' in dims else '')
        + ('. 소매는 목 뒤 기준으로 비교한 차이이며, 긴팔은 손목·반팔은 팔꿈치 기준 (cm)' if 'sleeve' in dims else '')
        + '</p>'
        '<ul class="fc-size__notes">' + ''.join(f'<li>{html.escape(n)}</li>' for n in notes) + '</ul></div>'
    )


def size_unknown_only(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
                      user_length=None, user_sleeve=None):
    """치수를 몰라요 버튼: 키·몸무게(·나이)로 추천 (합성 없음). 상자 안 키가 비어 있으면 위 '내 치수'의 키를 쓴다."""
    start = time.perf_counter()
    if unknown_height not in (None, '', 0):
        height = unknown_height
    advice = size_unknown_advice(chart_file, height, sex, weight, age, shoulder, chest, waist, user_length, user_sleeve)
    return advice, sec('03', time.perf_counter() - start)


# "치수를 몰라요" 상자의 제목·안내 + 이 상자 전용 스타일 (큰 글씨·강조 테두리·큰 버튼).
# (2026-11-23) 「치수를 몰라요」 상자의 스타일은 ui_style.CSS 로 옮겼다. 상자는 ② 치수의 알아요/몰라요 선택으로 바뀜


GARMENT_PHOTO_LABELS = {
    '상품 사진 (옷만 펴 놓고 찍음)': 'flat-lay',
    '착용 사진 (사람이 입고 찍음)': 'model',
}

PHOTO_HINT = _note('hint', ['올리는 순간 자세·거리를 검사해요. 정면 · 팔은 몸에서 주먹 하나 · 머리부터 발끝까지 화면 가득'])


def photo_status(person):
    """인물 사진을 올린 순간 자세·거리·역광을 검사해 안내한다 (app/photo_check.py).

    합성 한 장에 2분이 걸리므로, 규칙에 안 맞는 사진은 올리는 순간 알려주는 편이 낫다.
    포즈 인식(mediapipe)이 없거나 실패하면 photo_check 가 경고만 남기고 넘어간다.
    """
    if person is None:
        return PHOTO_HINT, None, sec('01')
    start = time.perf_counter()
    inspection = inspect_photo(person)
    check, guide = inspection.check, inspection.guide
    took = time.perf_counter() - start
    header = sec('01', took)
    if check.ok and not check.warnings:
        return _note('ok', [check.message()], took), guide, header
    return _note('err' if check.errors else 'warn', check.message().splitlines(), took), guide, header


def captured_review_status(review):
    """휴대폰에서 이미 검사한 결과를 PC 표시 형식으로 바꾼다. 모델은 다시 실행하지 않는다."""
    level = 'err' if review['errors'] else 'warn' if review['warnings'] else 'ok'
    return _note(level, review['message'].splitlines()), sec('01')


def garment_status(garment, garment_photo_label):
    """옷 사진을 올리거나 사진 종류를 바꾸면 검사해 안내한다 (app/garment_check.py).

    경고만 하고 합성은 막지 않는다. 기준은 FASHN 실험 결과에 맞췄다(docs/PLAN.md F-23).
    """
    if garment is None:
        return '', sec('02')
    start = time.perf_counter()
    check = check_garment(garment, photo_type=GARMENT_PHOTO_LABELS.get(garment_photo_label, 'flat-lay'))
    took = time.perf_counter() - start
    return (_note('ok' if check.suitable else 'warn', check.message().splitlines(), took),
            sec('02', took))


def postprocess(person, result, cloth_type):
    """옷 자리만 합성 결과, 얼굴·손·배경은 원본으로 (app/restore_original.py, docs/PLAN.md F-25).

    반환: (이미지, 안내 문구). 할 수 없으면 합성 결과를 그대로 돌려준다.
    """
    from PIL import ImageOps
    person = ImageOps.exif_transpose(person).convert('RGB')
    # FASHN 결과는 3:4. 원본 비율이 다르면 옷 자리가 어긋나므로 건너뛴다 (폰 세로 사진은 3:4)
    if abs(person.width / person.height - result.width / result.height) > 0.02:
        return result, '후처리 건너뜀 — 인물 사진이 3:4 비율이 아님'
    start = time.perf_counter()
    restored, mask = restore_original(person, result, CATEGORY_BY_CLOTH_TYPE[cloth_type])
    if mask is None:
        return result, '후처리 건너뜀 — 신체 부위 구분 모델(mediapipe)을 못 씀'
    return restored, f'후처리 {secs(time.perf_counter() - start)}'


def run(person, garment, cloth_label, garment_photo_label,
        chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
        user_length=None, user_sleeve=None):
    """합성 → 후처리 → 사이즈 추천. 설정은 엔진 기본값으로 고정한다(스텝 25 · guidance 2.5 · 시드 42).

    고급 설정(스텝·시드·후보 장수·후처리 끄기·사진 검사 무시)과 후처리 전후 비교는 2026-11-02에 뺐다.
    시드를 고정하면 같은 사진·옷은 늘 같은 결과라 시연 백업 이미지와 일치한다.
    """
    if person is None or garment is None:
        raise gr.Error('인물 사진과 옷 사진을 모두 올려주세요.')

    check = check_photo(person)
    if not check.ok:
        raise gr.Error(check.message() + '\n사진 검사 안내대로 다시 찍어 올려 주세요.')

    start = time.perf_counter()
    advice = auto_size_advice(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist, user_length, user_sleeve)
    size_header = sec('03', time.perf_counter() - start)

    cloth_type = CLOTH_LABELS[cloth_label]
    start = time.perf_counter()
    result, timing = try_on(
        person=person,
        garment=garment,
        cloth_type=cloth_type,
        garment_photo_type=GARMENT_PHOTO_LABELS[garment_photo_label],
        steps=DEFAULT_STEPS,
        guidance_scale=DEFAULT_GUIDANCE,
        seed=DEFAULT_SEED,
        return_timing=True,
    )
    restored, note = postprocess(person, result, cloth_type)
    info = f"합성 {secs(timing['total_s'])} · {note}"
    return restored, advice, info, size_header, sec('04', time.perf_counter() - start)


def recommended_size(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
                      user_length=None, user_sleeve=None):
    """사이즈 카드(auto_size_advice)와 같은 규칙으로 추천 사이즈 하나. 못 고르면 None."""
    if not chart_file:
        return None
    chart = load_chart(chart_file)
    est_height = unknown_height if unknown_height not in (None, '', 0) else height   # auto_size_advice 와 같게
    measured = {'shoulder_cm': shoulder, 'chest_circumference_cm': chest, 'waist_circumference_cm': waist}
    mode = size_input_mode(chart.category, sex, est_height, weight, measured)
    if mode == 'estimate':
        try:
            return recommend_unknown(chart, sex, float(est_height), float(weight), measured=measured,
                                     age=float(age) if age not in (None, '', 0) else None,
                                     user_length_cm=user_length, user_sleeve_cm=user_sleeve).recommendation.best.size
        except (ValueError, AttributeError):
            return None
    _chart, rec, error = _recommend(chart_file, est_height, shoulder, chest, waist, sex, user_length, user_sleeve)
    return None if error else rec.best.size


def size_preview(result, cloth_label, chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist,
                  user_length=None, user_sleeve=None):
    """사이즈별 예상 착용 모습 (F-39): 합성 결과를 추천 사이즈로 보고, 다른 사이즈는 총장 비율만큼 몸판 기장만 바꾼다."""
    def fail(text):
        return [], _note('warn', [text]), ''

    if result is None:
        return fail('먼저 「피팅 해보기」로 합성 결과를 만들어 주세요.')
    if CLOTH_LABELS[cloth_label] != 'upper':
        return fail('사이즈별 예상 착용 모습은 상의만 지원해요.')
    if not chart_file:
        return fail('치수표를 골라 주세요.')
    chart = load_chart(chart_file)
    base = recommended_size(chart_file, height, sex, unknown_height, weight, age, shoulder, chest, waist, user_length, user_sleeve)
    if base is None:
        return fail('추천 사이즈를 정하지 못했어요. 치수 또는 성별·키·몸무게를 넣어 주세요.')
    try:
        pictures = make_previews(result, chart.sizes, base)
    except PreviewError as e:
        return fail(str(e))
    return pictures, _note('ok', [
        f'합성 결과를 추천 사이즈 **{base}** 로 보고, 다른 사이즈는 치수표 총장 차이만큼 기장만 바꿨어요.',
        '어깨선, 소매, 몸판 폭, 핏은 바뀌지 않아요. 참고용 미리보기예요.']), compare_table_html(chart, base)


def compare_table_html(chart, base) -> str:
    """사이즈 비교 표 (디자인 시안 6번 DIFFERENCE): 사이즈별 치수와 추천 사이즈와의 차이."""
    dims = [d for d in ('length', 'chest', 'shoulder', 'waist') if any(d in row for row in chart.sizes.values())]
    if not dims:
        return ''
    head = ''.join(f'<th class="{"is-pick" if s == base else ""}">{html.escape(s)}'
                   f'{"<small>추천</small>" if s == base else ""}</th>' for s in chart.sizes)
    rows = []
    for d in dims:
        ref = chart.sizes.get(base, {}).get(d)
        cells = []
        for s, row in chart.sizes.items():
            v = row.get(d)
            if v is None:
                cells.append('<td>-</td>')
                continue
            diff = '' if s == base or ref is None else f'<small>{v - ref:+g}</small>'
            cells.append(f'<td class="{"is-pick" if s == base else ""}">{v:g}{diff}</td>')
        label = '총장' if d == 'length' else ko(d)
        rows.append(f'<tr><td class="fc-cmp__name">{html.escape(label)}</td>{"".join(cells)}</tr>')
    return (f'<div class="fc-cmp"><p class="fc-eyebrow">Difference</p>'
            f'<table class="fc-cmp__table"><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            '<p class="fc-help">단위 cm (옷 단면). 작은 숫자는 추천 사이즈와의 차이예요.</p></div>')


# gradio 6부터 theme·css·head 는 Blocks() 가 아니라 launch() 인자다 (Colab은 최신을 설치한다)
GRADIO6 = int(gr.__version__.split('.')[0]) >= 6

# ---- 단계별 화면 (2026-11-23, design/ 시안 6장 기준) ----------------------------------------------
# ① 사진 → ② 치수 → ③ 결과 → ④ 사이즈 비교. 탭 머리가 단계 표시를 겸한다.
# 단계 이동은 버튼에 핸들러를 하나 더 거는 방식(go_*)이라, 무거운 처리(run 등)와 동시에 실행돼 바로 다음 탭이 보인다.
MEASURE_MODES = ['치수를 몰라요 · 키·몸무게로 추정', '치수를 알아요 · 줄자로 잰 값']


def go_measure():
    return gr.Tabs(selected='measure')


def go_result():
    return gr.Tabs(selected='result')


def go_compare():
    return gr.Tabs(selected='compare')


def switch_measure_mode(mode):
    """알아요/몰라요에 맞는 칸만 보이고, 숨기는 쪽 값은 비운다 (숨은 값이 추천에 섞이지 않게)."""
    known = mode == MEASURE_MODES[1]
    est = gr.update(value=None) if known else gr.update()        # 몸무게, 나이 (알아요면 비움). 키·성별은 공통 칸
    tape = gr.update() if known else gr.update(value=None)       # 어깨, 가슴, 허리, 총장, 소매 (몰라요면 비움)
    return gr.update(visible=not known), gr.update(visible=known), est, est, tape, tape, tape, tape, tape


SIZE_PLACEHOLDER = ('<div class="fc-size"><p class="fc-eyebrow">Size</p>'
                    '<p class="fc-size__msg">② 치수에서 <b>사이즈만 보기</b>나 <b>피팅 해보기</b>를 누르면 '
                    '추천 사이즈가 여기 나와요.</p></div>')


with gr.Blocks(title='FITCHECK — 가상 피팅', **({} if GRADIO6 else STYLE)) as demo:
    mobile_capture_ui = MobileCaptureUI(demo)
    main_header = gr.HTML(HEADER_HTML, padding=False)

    with gr.Tabs(selected='photo', elem_classes='fc-stepper') as steps:
        # ① 사진 -----------------------------------------------------------------------------------
        with gr.Tab('01  사진', id='photo'):
            # 섹션 제목 줄도 출력이다 — 각 단계가 끝나면 걸린 시간 배지를 붙여 다시 그린다
            sec1_out = gr.HTML(sec('01'), padding=False)
            with gr.Accordion('업로드 가이드 · 사진 촬영 기준 보기', open=False):
                gr.Image(value=PHOTO_UPLOAD_GUIDE, show_label=False, interactive=False,
                         container=False, height=680)
            with gr.Row(equal_height=False):
                person_in = gr.Image(label='인물 사진', type='pil', height=380, elem_id='fc-person-photo')
                # 초록 = 통과, 빨강 = 다시 찍기. 노란 막대 = 필요한 코~발목 길이, 그 옆 막대 = 사진 속 길이 (app/photo_guide.py)
                photo_guide_out = gr.Image(label='사진 검사 결과 (초록 통과, 빨강 다시 찍기)',
                                           type='pil', height=380, interactive=False, elem_id='fc-photo-guide')
            photo_status_out = gr.HTML(PHOTO_HINT, padding=False, elem_id='fc-photo-status')
            mobile_capture_ui.pc_controls(person_in, photo_guide_out, photo_status_out, sec1_out,
                                          inspect_person=photo_status, render_review=captured_review_status)

            sec2_out = gr.HTML(sec('02'), padding=False)
            with gr.Row(equal_height=False):
                garment_in = gr.Image(label='옷 사진', type='pil', height=380)
                with gr.Column():
                    cloth_in = gr.Radio(choices=list(CLOTH_LABELS.keys()), value='상의', label='옷 종류')
                    garment_photo_in = gr.Radio(choices=list(GARMENT_PHOTO_LABELS.keys()),
                                                value='상품 사진 (옷만 펴 놓고 찍음)', label='옷 사진 종류')
                    garment_status_out = gr.HTML('', padding=False)
            with gr.Row(elem_classes='fc-actions'):
                next_measure_btn = gr.Button('다음 · 내 치수 넣기  →', variant='primary', size='lg',
                                             elem_classes='fc-cta')

        # ② 치수 -----------------------------------------------------------------------------------
        with gr.Tab('02  치수', id='measure'):
            sec3_out = gr.HTML(sec('03'), padding=False)
            mode_in = gr.Radio(choices=MEASURE_MODES, value=MEASURE_MODES[0], show_label=False,
                               elem_classes='fc-mode')
            with gr.Row():
                height_in = gr.Number(value=None, label='키 (cm)', placeholder='예: 172')
                sex_in = gr.Radio(choices=['남', '여'], value=None, label='성별')
            # 상자 안 키 칸은 '키' 하나로 합쳤다. 기존 처리 함수의 인자를 그대로 쓰려고 빈 칸으로 남겨 둔다
            unknown_height_in = gr.Number(value=None, visible=False)
            with gr.Group(visible=True, elem_classes='fc-modebox') as unknown_box:
                with gr.Row():
                    weight_in = gr.Number(value=None, label='몸무게 (kg)', placeholder='예: 68')
                    # F-40: 선택 입력. 넣으면 나이를 더한 식으로 추정(허리 오차 17% 감소), 비우면 키·몸무게 식
                    age_in = gr.Number(value=None, label='나이 (선택)', placeholder='예: 24')
                gr.HTML('<p class="fc-help">한국인 5,092명 실측 데이터(사이즈코리아)로 가슴, 어깨, 허리를 추정해요. '
                        '나이를 넣으면 허리(바지) 추정이 더 정확해져요.</p>', padding=False)
            with gr.Group(visible=False, elem_classes='fc-modebox') as known_box:
                with gr.Row():
                    shoulder_in = gr.Number(value=None, label='어깨너비 (cm)', placeholder='어깨 끝에서 끝까지')
                    chest_in = gr.Number(value=None, label='가슴둘레 (cm)', placeholder='가장 두꺼운 곳 한 바퀴')
                    waist_in = gr.Number(value=None, label='허리둘레 (cm)', placeholder='배꼽 높이 한 바퀴')
                with gr.Row():
                    # 2026-12-05: 총장·소매는 몸에서 재기 어려워 잘 맞는 상의의 치수를 받는다 (알아요 모드만)
                    # 12/6: 하의 치수표면 같은 칸을 잘 맞는 바지 총장으로 쓴다
                    length_in = gr.Number(value=None, label='총장 (cm)', placeholder='잘 맞는 상의 또는 바지 총장')
                    sleeve_in = gr.Number(value=None, label='소매길이 (cm)', placeholder='잘 맞는 상의 소매길이')
                gr.HTML('<p class="fc-help">아는 것만 넣어도 돼요. 둘레로 넣으면 치수표의 단면과 자동으로 맞춰요 '
                        '(가슴둘레 96 → 단면 48). 빈 칸은 성별과 몸무게가 있으면 추정으로 채워요. '
                        '총장, 소매길이는 잘 맞는 같은 종류의 옷(상의면 같은 반팔이나 긴팔, 바지면 바지)을 눕혀 잰 길이예요. '
                        '상의 총장을 비우면 사이즈코리아로 추정한 몸통 길이에 맞춘 목표 총장과 비교하고, '
                        '바지 총장을 비우면 총장은 점수에 넣지 않아요.</p>',
                        padding=False)

            _initial = list_charts('upper')
            chart_in = gr.Dropdown(choices=_initial, value=(_initial or [None])[0],
                                   label='옷 치수표 (옷 종류에 맞춰 바뀜)')
            with gr.Accordion('목록에 없는 옷이면 · 치수표 사진 올리기', open=False):
                chart_photo_in = gr.Image(label='치수표 사진 (올리면 자동으로 읽어요)', type='pil', height=220)
                chart_status_out = gr.HTML(
                    '<p class="fc-help">쇼핑몰의 실측 사이즈 표를 캡처해 올리면 표로 읽어서 위 목록에 추가해요. '
                    '읽은 숫자를 확인한 뒤 사이즈를 보세요.</p>', padding=False)
                chart_json_in = gr.Code(label='읽은 치수표 · 틀린 숫자는 고칠 수 있어요', language='json',
                                        interactive=True, lines=8)
                chart_save_btn = gr.Button('고친 내용으로 저장', variant='secondary')
                chart_file_out = gr.File(label='JSON 파일', interactive=False, height=90)
            gr.HTML('<p class="fc-help">레귤러핏 옷 기준이라, 처음부터 크게 나온 오버핏 옷은 크게 추천될 수 있어요.</p>',
                    padding=False)
            with gr.Row(elem_classes='fc-actions'):
                size_btn = gr.Button('사이즈만 보기', variant='secondary', size='lg', scale=2)
                run_btn = gr.Button('피팅 해보기  →', variant='primary', size='lg', scale=3, elem_classes='fc-cta')

        # ③ 결과 -----------------------------------------------------------------------------------
        with gr.Tab('03  결과', id='result'):
            sec4_out = gr.HTML(sec('04'), padding=False)
            with gr.Row(equal_height=False, elem_classes='fc-main'):
                with gr.Column(scale=5):
                    result_out = gr.Image(label='피팅 결과 · 「피팅 해보기」를 누르면 여기 나와요', type='pil',
                                          height=640, interactive=False)
                    info_out = gr.Markdown(elem_classes='fc-info')
                with gr.Column(scale=5):
                    size_out = gr.HTML(SIZE_PLACEHOLDER, padding=False)
                    compare_btn = gr.Button('사이즈별 예상 모습 보기  →', variant='primary', size='lg',
                                            elem_classes='fc-cta')

        # ④ 사이즈 비교 ------------------------------------------------------------------------------
        with gr.Tab('04  사이즈 비교', id='compare'):
            gr.HTML(section('05', '사이즈 비교', '같은 옷, 사이즈만 다르게'), padding=False)
            # F-39: 합성 결과의 총장만 치수표 비율대로 바꾼 참고용 미리보기 (상의)
            preview_status_out = gr.HTML('', padding=False)
            preview_out = gr.Gallery(label='사이즈별 예상 모습 · 총장만 반영', columns=3, height=520,
                                     object_fit='contain', interactive=False)
            compare_out = gr.HTML('', padding=False)

    mobile_capture_ui.bind(main_header, steps)

    # 옷 종류를 바꾸면 그에 맞는 치수표만 남긴다
    cloth_in.change(fn=charts_for_cloth, inputs=[cloth_in], outputs=[chart_in])
    # 총장 칸은 상의면 상의 총장, 하의면 바지 총장이다. 옷 종류가 바뀌면 남은 값이 다른 뜻으로 쓰이지 않게 비운다 (12/6)
    cloth_in.change(fn=lambda _cloth: (None, None), inputs=[cloth_in], outputs=[length_in, sleeve_in])
    # 기다리는 동안 출력 칸마다 Gradio 진행률(몇 초·몇 %)이 겹쳐 떠서 모두 끈다
    quiet = dict(show_progress='hidden')

    # 인물 사진의 직접 입력/삭제와 휴대폰 수신은 pc_controls에서 함께 처리한다.
    # 옷 사진도 올리는 순간 검사한다. 사진 종류(상품/착용)에 따라 기준이 달라 둘 다 연결한다
    garment_in.change(fn=garment_status, inputs=[garment_in, garment_photo_in],
                      outputs=[garment_status_out, sec2_out], **quiet)
    garment_photo_in.change(fn=garment_status, inputs=[garment_in, garment_photo_in],
                            outputs=[garment_status_out, sec2_out], **quiet)
    mode_in.change(fn=switch_measure_mode, inputs=[mode_in],
                   outputs=[unknown_box, known_box, weight_in, age_in, shoulder_in, chest_in, waist_in, length_in, sleeve_in],
                   **quiet)
    next_measure_btn.click(fn=go_measure, inputs=None, outputs=[steps], **quiet)

    run_btn.click(fn=go_result, inputs=None, outputs=[steps], **quiet)
    run_btn.click(
        fn=run,
        inputs=[person_in, garment_in, cloth_in, garment_photo_in,
                chart_in, height_in, sex_in, unknown_height_in, weight_in, age_in, shoulder_in, chest_in, waist_in, length_in, sleeve_in],
        outputs=[result_out, size_out, info_out, sec3_out, sec4_out], **quiet,
    )
    size_btn.click(fn=go_result, inputs=None, outputs=[steps], **quiet)
    size_btn.click(
        fn=size_only,
        inputs=[chart_in, height_in, sex_in, unknown_height_in, weight_in, age_in, shoulder_in, chest_in, waist_in, length_in, sleeve_in],
        outputs=[size_out, sec3_out], **quiet,
    )
    # 치수표 사진은 올리는 순간 읽는다. 잘못 읽은 숫자는 JSON 칸에서 고쳐 다시 저장한다
    chart_photo_in.upload(fn=read_chart_photo, inputs=[chart_photo_in, cloth_in],
                          outputs=[chart_status_out, chart_in, chart_json_in, chart_file_out], **quiet)
    chart_save_btn.click(fn=save_chart_text, inputs=[chart_json_in, cloth_in],
                         outputs=[chart_status_out, chart_in, chart_json_in, chart_file_out], **quiet)
    compare_btn.click(fn=go_compare, inputs=None, outputs=[steps], **quiet)
    compare_btn.click(
        fn=size_preview,
        inputs=[result_out, cloth_in, chart_in, height_in, sex_in, unknown_height_in, weight_in, age_in,
                shoulder_in, chest_in, waist_in, length_in, sleeve_in],
        outputs=[preview_out, preview_status_out, compare_out], **quiet,
    )


if __name__ == '__main__':
    from app_server import run_server

    share_mode = os.environ.get('FITCHECK_SHARE_MODE', 'gradio')
    if share_mode not in ('gradio', 'ngrok'):
        sys.exit('FITCHECK_SHARE_MODE는 gradio 또는 ngrok을 선택하세요.')
    print('모델 로딩 중... (최초 1회)', flush=True)
    load_models()
    # 첫 사용자가 컴파일 시간(약 90초)을 떠안지 않게 미리 한 장 돌려 둔다
    print('준비 운동 중... (torch.compile, 약 1~2분)', flush=True)
    print('준비 운동 완료:', warmup(), '초', flush=True)
    print('치수표 글자 인식 모델 준비 중...', flush=True)
    ocr_problem = prepare_readers()
    if ocr_problem:
        print('치수표 사진 읽기를 쓸 수 없습니다:', ocr_problem, flush=True)
    print('로딩 완료. Gradio 실행합니다.', flush=True)
    run_server(demo, STYLE if GRADIO6 else {}, mode=share_mode)
