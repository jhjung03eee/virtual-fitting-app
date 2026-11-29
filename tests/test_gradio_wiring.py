"""Gradio 앱의 배선(wiring)을 GPU 없이 검사한다.

`gradio_app.py` 는 gradio와 tryon_core(torch)를 임포트하므로 로컬에서 실행할 수
없다. 그래서 **소스를 AST로 읽어서** 검사한다.

여기서 잡으려는 것은 딱 하나, **실행해야만 드러나는 배선 실수**다.
`run()` 의 인자 개수와 `click(inputs=[...])` 의 개수가 어긋나면 앱은 멀쩡히
뜨고 버튼을 누르는 순간 터진다. 이 프로젝트에서 인자를 여러 번 추가했고
(scheduler, guidance, seed, 배경 정규화, 신체 치수 5개) 그때마다 두 곳을
같이 고쳐야 했다. 한 번이라도 놓치면 Kaggle에 올려 띄워보기 전까지 모른다.
"""
import ast
import os
import unittest

APP_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app', 'gradio_app.py')


def load_tree():
    with open(APP_PATH, encoding='utf-8') as f:
        return ast.parse(f.read())


def find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def find_click_calls(tree):
    """`something.click(...)` 호출을 전부 찾는다."""
    calls = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ('click', 'change')):
            calls.append(node)
    return calls


def keyword(call, name):
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


class TestGradioWiring(unittest.TestCase):
    def setUp(self):
        self.tree = load_tree()

    def test_app_parses(self):
        self.assertIsNotNone(self.tree)

    def test_every_handler_input_count_matches_signature(self):
        """click/change의 inputs 개수가 처리 함수의 인자 개수와 같아야 한다.

        어긋나면 앱은 뜨지만 버튼을 누르는 순간 TypeError로 죽는다.
        """
        checked = 0
        for call in find_click_calls(self.tree):
            fn = keyword(call, 'fn')
            inputs = keyword(call, 'inputs')
            if not isinstance(fn, ast.Name) or not isinstance(inputs, ast.List):
                continue
            handler = find_function(self.tree, fn.id)
            if handler is None:
                continue

            expected = len(handler.args.args)
            defaults = len(handler.args.defaults)
            actual = len(inputs.elts)
            self.assertTrue(
                expected - defaults <= actual <= expected,
                f'{fn.id}(): 인자 {expected}개(기본값 {defaults}개)인데 '
                f'inputs 는 {actual}개다. 둘을 같이 고쳐야 한다.',
            )
            checked += 1
        self.assertGreater(checked, 0, 'click 핸들러를 하나도 찾지 못했다')

    def test_outputs_count_matches_return(self):
        """outputs 개수가 처리 함수가 돌려주는 값의 개수와 같아야 한다."""
        for call in find_click_calls(self.tree):
            fn = keyword(call, 'fn')
            outputs = keyword(call, 'outputs')
            if not isinstance(fn, ast.Name) or not isinstance(outputs, ast.List):
                continue
            handler = find_function(self.tree, fn.id)
            if handler is None:
                continue

            returns = [n for n in ast.walk(handler)
                       if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]
            if not returns:
                continue
            counts = {len(r.value.elts) for r in returns}
            self.assertEqual(
                counts, {len(outputs.elts)},
                f'{fn.id}(): 반환값 {counts}개인데 outputs 는 {len(outputs.elts)}개다',
            )

    def test_handlers_exist(self):
        """fn= 으로 지정한 함수가 실제로 정의돼 있어야 한다."""
        for call in find_click_calls(self.tree):
            fn = keyword(call, 'fn')
            if isinstance(fn, ast.Name):
                self.assertIsNotNone(
                    find_function(self.tree, fn.id),
                    f'{fn.id}() 가 정의돼 있지 않다',
                )

    def test_imports_from_engine_all_exist(self):
        """gradio_app 이 합성 엔진(fashn_core)에서 가져오는 이름이 실제로 있는지.

        `from tryon_core import DEFAULT_STEPS` 같은 줄은 앱을 띄우는 순간
        ImportError로 죽는다. 로컬에서는 torch가 없어 gradio_app을 임포트할 수
        없으므로 Kaggle에 올려야 알 수 있었는데, 실제로 그렇게 한 번 터졌다.
        두 파일 모두 AST로 읽으면 GPU 없이 잡을 수 있다.
        엔진은 2026-09-15 CatVTON(tryon_core) → FASHN(fashn_core)으로 바뀌었다.
        """
        core_path = os.path.join(os.path.dirname(APP_PATH), 'fashn_core.py')
        with open(core_path, encoding='utf-8') as f:
            core = ast.parse(f.read())

        defined = set()
        for node in core.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Assign):
                defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, ast.ImportFrom):
                defined.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Import):
                defined.update((a.asname or a.name).split('.')[0] for a in node.names)

        wanted = [a.name for node in ast.walk(self.tree)
                  if isinstance(node, ast.ImportFrom) and node.module == 'fashn_core'
                  for a in node.names]
        self.assertTrue(wanted, 'gradio_app 이 fashn_core 에서 아무것도 안 가져온다')

        missing = [name for name in wanted if name not in defined]
        self.assertEqual(
            missing, [],
            f'fashn_core 에 없는 이름을 가져온다: {missing}. 앱 시작 시 ImportError가 난다.',
        )

    def test_run_passes_garment_photo_type(self):
        """옷 사진 종류(상품/착용) 선택이 try_on 까지 실제로 전달되는지.

        UI에 위젯만 추가하고 넘기는 것을 잊으면 선택이 아무 일도 안 한다.
        FASHN은 상품 사진이면 옷 사진에서 포즈를 찾지 않는 등 처리가 달라진다.
        """
        run = find_function(self.tree, 'run')
        self.assertIsNotNone(run)
        names = [a.arg for a in run.args.args]
        self.assertIn('garment_photo_label', names)

        source = ast.unparse(run)
        self.assertIn('garment_photo_type=', source,
                      'run() 이 try_on 에 garment_photo_type 을 넘기지 않는다')


    def test_photo_check_is_wired(self):
        """사진 검사(app/photo_check.py)가 앱에 실제로 붙어 있는지.

        ① 직접 입력은 검사하고 휴대폰은 캐시한 결과를 표시한다. ② 합성 전에도 막는다.
        위젯만 만들고 연결을 잊으면 검사가 아무 일도 안 한다.
        """
        source = ast.unparse(self.tree)
        self.assertIn('from photo_check import check_photo', source,
                      'gradio_app 이 photo_check 를 가져오지 않는다')

        status = find_function(self.tree, 'photo_status')
        self.assertIsNotNone(status, 'photo_status() 가 없다 (업로드 시 검사 표시)')
        self.assertIn('inspect_photo(', ast.unparse(status),
                      'photo_status() 가 PC/모바일 공통 사진 검사를 사용하지 않는다')

        bindings = [node for node in ast.walk(self.tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'pc_controls']
        self.assertEqual(len(bindings), 1)
        self.assertEqual(ast.unparse(keyword(bindings[0], 'inspect_person')), 'photo_status')
        self.assertEqual(ast.unparse(keyword(bindings[0], 'render_review')), 'captured_review_status')
        self.assertEqual([ast.unparse(arg) for arg in bindings[0].args],
                         ['person_in', 'photo_guide_out', 'photo_status_out', 'sec1_out'])

        run = find_function(self.tree, 'run')
        self.assertIn('check_photo(', ast.unparse(run),
                      'run() 이 합성 전에 사진 검사를 하지 않는다')

    def test_garment_check_is_wired(self):
        """옷 사진 검사(app/garment_check.py)가 옷 사진·사진 종류 변경 양쪽에 붙어 있는지.

        사진 종류(상품/착용)에 따라 기준이 달라서, 종류만 바꿔도 다시 검사해야 한다.
        """
        source = ast.unparse(self.tree)
        self.assertIn('from garment_check import check_garment', source)

        status = find_function(self.tree, 'garment_status')
        self.assertIsNotNone(status, 'garment_status() 가 없다')
        self.assertIn('photo_type=', ast.unparse(status),
                      'garment_status() 가 사진 종류를 검사에 넘기지 않는다')

        wired = [ast.unparse(call.func.value) for call in find_click_calls(self.tree)
                 if isinstance(keyword(call, 'fn'), ast.Name) and keyword(call, 'fn').id == 'garment_status']
        self.assertIn('garment_in', wired, '옷 사진 업로드에 garment_status 가 연결돼 있지 않다')
        self.assertIn('garment_photo_in', wired, '사진 종류 변경에 garment_status 가 연결돼 있지 않다')

    def test_restore_is_wired(self):
        """후처리(원본 되돌리기, app/restore_original.py)가 run() 에 항상 붙어 있는지.

        발표 파이프라인은 사진 검사 → 합성 → 후처리 → 사이즈 추천이다. 모듈만 있고
        앱에 안 붙어 있으면 시연에서 3단계가 빠진다. (끄는 설정은 2026-11-02에 뺐다)
        """
        run = find_function(self.tree, 'run')
        self.assertIn('postprocess(', ast.unparse(run), 'run() 이 후처리를 부르지 않는다')
        post = find_function(self.tree, 'postprocess')
        self.assertIsNotNone(post, 'postprocess() 가 없다')
        self.assertIn('restore_original(', ast.unparse(post))

    def test_run_uses_engine_defaults(self):
        """설정 화면을 뺐으므로 run() 이 엔진 기본값(스텝·guidance·시드)을 그대로 넘기는지.

        시드가 고정이어야 같은 사진·옷이 늘 같은 결과가 되고, 시연 백업 이미지와 일치한다.
        """
        source = ast.unparse(find_function(self.tree, 'run'))
        for name in ('DEFAULT_STEPS', 'DEFAULT_GUIDANCE', 'DEFAULT_SEED'):
            self.assertIn(name, source, f'run() 이 {name} 을 쓰지 않는다')


if __name__ == '__main__':
    unittest.main()
