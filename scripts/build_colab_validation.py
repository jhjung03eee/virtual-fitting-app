"""Build an upload-only Colab bundle from master + local changes, without commits.

Uses a three-way file merge in memory/temporary files. Never modifies the working
branch or writes Git credentials, photos, raw measurements, caches or weights.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FASHN_COMMIT = '7c0f10af3f91ad4048fe9729c470a13ef905d25a'


def eligible(name):
    """Allow code and tracked numeric tables; exclude personal/runtime files."""
    path = Path(name)
    if name in ('README.md', 'docs/VALIDATION_COLAB.md', 'validation/requirements-colab.txt'):
        return True
    if path.parent.as_posix() in ('app', 'scripts', 'tests') and path.suffix == '.py':
        return True
    if name == 'app/assets/photo_upload_guide.png':
        return True
    if name in {f'app/assets/{part}' for part in ('mobile_capture.html', 'mobile_capture.css',
                                                'mobile_capture.js', 'pc_capture_receipt.js')}:
        return True
    return (path.parent.as_posix() in ('data/size_charts', 'data/body_models')
            and path.suffix == '.json' and not path.name.startswith('uploaded_'))


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def snapshot(ref):
    data = git('archive', '--format=tar', ref)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {item.name: archive.extractfile(item).read() for item in archive
                if item.isfile() and eligible(item.name)}


def normalize(name, data):
    return data.replace(b'\r\n', b'\n') if data is not None and not name.endswith('.png') else data


def merge_file(name, base, local, master):
    if local == base:
        return master
    if master == base or local == master:
        return local
    if None in (base, local, master) or name.endswith('.png'):
        raise ValueError(f'master와 로컬 변경이 충돌해요: {name}')
    with tempfile.TemporaryDirectory() as temporary:
        files = [Path(temporary) / label for label in ('local', 'base', 'master')]
        for path, data in zip(files, (local, base, master)):
            path.write_bytes(data)
        result = subprocess.run(['git', 'merge-file', '-p', *map(str, files)], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        if result.returncode:
            raise ValueError(f'master와 로컬 변경이 충돌해요: {name}. 검증본을 만들지 않았습니다.')
        return result.stdout


def cell(kind, source):
    source = textwrap.dedent(source).strip() + '\n'
    result = {'cell_type': kind, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        ast.parse(source)
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    cells = [cell('markdown', '''
        # FitCheck · 푸시 전 실제 GPU 검증

        **이 노트북과 함께 받은 `FitCheck_GPU_validation.zip`을 사용하세요.**
        앱 코드는 GitHub에서 clone/pull하지 않습니다. 최신 master와 로컬 수정본을 합친 ZIP만 실행합니다.
        FASHN 엔진은 실제 모델이며, 합성 대체 이미지를 반환하는 UI 미리보기를 사용하지 않습니다.

        1. `런타임 → 런타임 유형 변경 → T4 GPU`를 선택하세요. TPU는 사용할 수 없습니다.
        2. 아래 셀을 위에서부터 차례대로 실행하세요.
        3. 실행 셀에서 공개 링크를 PC로 열고 휴대폰 QR 촬영부터 실제 합성까지 검사하세요.
        4. 끝나면 실행 셀을 중지하고 마지막 셀에 검사 결과를 기록하세요.

        **준비가 끝났다는 출력은 전체 기능 검증 통과를 뜻하지 않습니다.** 마지막 조작 검사는 직접 해야 합니다.
        본인 사진과 사용 권한이 있는 옷 사진을 웹에서 올리세요. ZIP에는 개인 사진/인증키/가중치가 없습니다.
    '''), cell('code', '''
        # 1. GPU 확인 (패키지 설치 전에 확인)
        import subprocess
        import sys
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'],
                                    capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError('T4 GPU 런타임으로 변경한 뒤 다시 실행하세요.') from None
        if result.returncode:
            raise RuntimeError('T4 GPU 런타임으로 변경한 뒤 다시 실행하세요.')
        print(result.stdout)
    '''), cell('code', '''
        # 2. 로컬에서 만든 ZIP 업로드 및 파일 무결성 확인
        from google.colab import files
        from pathlib import Path, PurePosixPath
        import hashlib
        import io
        import json
        import zipfile

        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError('FitCheck_GPU_validation.zip 한 개만 선택하세요.')
        raw = next(iter(uploaded.values()))
        bundle_sha = hashlib.sha256(raw).hexdigest()
        target = Path('/content/fitcheck-validation') / bundle_sha[:12]
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or len(names) > 500:
                raise ValueError('ZIP 파일 목록이 올바르지 않습니다.')
            if sum(item.file_size for item in archive.infolist()) > 64 * 1024 * 1024:
                raise ValueError('검증용 소스 ZIP이 아닙니다. 사진이나 모델을 넣지 마세요.')
            for name in names:
                path = PurePosixPath(name)
                if (path.is_absolute() or '..' in path.parts or not path.parts
                        or path.parts[0] != 'fitcheck' or str(path) != name
                        or '\\\\' in name or ':' in name):
                    raise ValueError('ZIP 경로가 올바르지 않습니다.')
            manifest = json.loads(archive.read('fitcheck/validation_manifest.json'))
            expected = {'fitcheck/' + name for name in manifest['files']} | {'fitcheck/validation_manifest.json'}
            if set(names) != expected:
                raise ValueError('manifest와 ZIP 파일 목록이 다릅니다.')
            for name, expected_sha in manifest['files'].items():
                if hashlib.sha256(archive.read('fitcheck/' + name)).hexdigest() != expected_sha:
                    raise ValueError('파일 해시 불일치: ' + name)
            # Only regular bytes are written; archive attributes/symlinks are not extracted.
            for name in names:
                destination = target.joinpath(*PurePosixPath(name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))
        APP = target / 'fitcheck'
        TOOL = APP / 'scripts/colab_validation.py'
        print('실행할 업로드 수정본:', APP)
        print('master 기준 커밋:', manifest['master_commit'])
        print('소스 파일 수:', len(manifest['files']))
        subprocess.run([sys.executable, str(TOOL), 'verify'], check=True)
        del uploaded, raw
    '''), cell('markdown', '''
        ### 공유 방식 선택
        기본 `gradio`로 검사하세요. 같은 공개 링크로 PC와 휴대폰을 열어야 합니다.
        Gradio 공유 서버/인증서 오류가 발생하면 이 선택을 `ngrok`으로 바꿔 기능을 검사할 수 있습니다.
        **ngrok으로 통과한 결과는 Gradio 공유 링크 통과로 기록되지 않습니다.**
        ngrok 계정의 동시 연결 한도에 걸리면 로컬에서 쓰던 ngrok부터 종료해야 할 수 있습니다.
    '''), cell('code', '''
        # 3. 의존성 설치. FASHN 소스 커밋은 manifest에 고정되어 있습니다.
        SHARE_MODE = "gradio" # @param ["gradio", "ngrok"]
        import os
        import getpass
        def run_step(command):
            process = subprocess.Popen([sys.executable, '-u', str(TOOL), command, '--mode', SHARE_MODE],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                if process.wait():
                    raise RuntimeError(f'{command} 단계가 실패했어요. 바로 위에 출력된 실제 오류를 확인하세요.')
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        run_step('install')
        if SHARE_MODE == 'ngrok':
            os.environ['NGROK_AUTHTOKEN'] = getpass.getpass('ngrok Authtoken (화면에 표시되지 않음): ').strip()
        else:
            os.environ.pop('NGROK_AUTHTOKEN', None)
    '''), cell('code', '''
        # 4. 공개 HTTPS 연결부터 검사. 실패하면 아래 모델 다운로드로 진행하지 마세요.
        run_step('probe')
    '''), cell('code', '''
        # 5. 실제 합성 가중치 다운로드. 파일마다 캐시를 확인하므로 재실행할 수 있습니다.
        run_step('weights')
    '''), cell('code', '''
        # 6. GPU / 의존성 / 실제 MediaPipe / 전체 단위 검사
        run_step('check')
    '''), cell('markdown', '''
        ### 앱에서 확인할 항목
        - PC에서 공개 링크 열기 → QR 발급 → 휴대폰에서 카메라 켜기 또는 사진 파일 선택.
        - 촬영/검사 통과 후 PC의 인물 사진과 검사 결과가 함께 자동 반영되는지.
        - 휴대폰에서 파일 선택/미리보기/검사 후 PC 등록이 되는지(카메라 권한 없이도 가능).
        - 같은 QR에서 다른 파일 선택/재촬영 및 PC에서 파일 교체가 되는지.
        - 옷 사진과 치수/치수표를 입력한 뒤 사이즈 추천이 나오는지.
        - `피팅 해보기`를 눌러 실제 옷 합성 결과가 나오는지.
        - 연결 취소/만료, 권한 거부/전송 실패 후 다시 진행할 수 있는지.

        앱 준비에는 모델 로딩과 torch.compile 첫 실행 시간이 추가됩니다.
        **검사가 끝나면 7번 실행 셀의 중지 버튼을 눌러 GPU 앱을 종료한 뒤 8번을 실행하세요.**
    '''), cell('code', '''
        # 7. 실제 앱 실행 — 이 셀은 앱을 사용하는 동안 실행 상태로 유지됩니다.
        import signal
        process = subprocess.Popen([sys.executable, '-u', str(TOOL), 'serve', '--mode', SHARE_MODE],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, cwd=APP)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError('앱 실행이 실패했습니다. 위 오류를 확인하세요.')
        except KeyboardInterrupt:
            print('검증 앱을 종료합니다.')
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            os.environ.pop('NGROK_AUTHTOKEN', None)
    '''), cell('code', '''
        # 8. 직접 확인한 항목만 체크한 뒤 실행. 기본값은 모두 미검증입니다.
        qr_camera = False # @param {type:"boolean"}
        pc_photo_and_review = False # @param {type:"boolean"}
        photo_replacement = False # @param {type:"boolean"}
        size_recommendation = False # @param {type:"boolean"}
        actual_tryon = False # @param {type:"boolean"}
        error_recovery = False # @param {type:"boolean"}
        manual = dict(qr_camera=qr_camera, pc_photo_and_review=pc_photo_and_review,
                      photo_replacement=photo_replacement, size_recommendation=size_recommendation,
                      actual_tryon=actual_tryon, error_recovery=error_recovery)
        evidence = {}
        for name in ('environment', 'sharing', 'launch'):
            path = APP / '.validation' / (name + '.json')
            evidence[name] = json.loads(path.read_text()) if path.is_file() else {}
        sys.path.insert(0, str(APP / 'scripts'))
        from colab_validation import validation_status
        status = validation_status(evidence, manual)
        report = dict(status=status, master_commit=manifest['master_commit'], bundle_sha256=bundle_sha,
                      fashn_commit=manifest['fashn_commit'], manual_checks=manual, evidence=evidence)
        report_path = APP / '.validation' / 'FitCheck_validation_result.json'
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('결과:', status, '(pending=미완료 / passed_ngrok_only=Gradio 공유 경로는 미검증)')
        files.download(str(report_path))
    '''), cell('markdown', '''
        참고: [Colab 파일 업로드](https://colab.research.google.com/notebooks/io.ipynb),
        [Gradio 공유 링크](https://www.gradio.app/guides/sharing-your-app),
        [FASHN 공식 설치/가중치](https://github.com/fashn-AI/fashn-vton-1.5).
        세션을 닫으면 링크가 끊깁니다. 실제 카메라/합성 결과가 확인되기 전에는 master에 병합하지 마세요.
    ''')]
    for index, item in enumerate(cells):
        item['id'] = f'fitcheck-validate-{index}'
        item['metadata']['id'] = f'fitcheck-validate-{index}'
    return {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
            'metadata': {'colab': {'name': 'FitCheck_GPU_validation.ipynb', 'provenance': []},
                         'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}, 'accelerator': 'GPU'}}


def build(master_ref, output):
    master = git('rev-parse', master_ref).decode().strip()
    head = git('rev-parse', 'HEAD').decode().strip()
    base = git('merge-base', 'HEAD', master).decode().strip()
    snapshots = {}
    for ref in {master, head, base}:
        snapshots[ref] = snapshot(ref)
    ancestor, upstream, local = snapshots[base], snapshots[master], {}
    untracked = git('ls-files', '--others', '--exclude-standard', '-z').decode('utf-8').split('\0')
    for name in set(snapshots[head]) | {name for name in untracked if eligible(name)}:
        # Numeric tables are included only when tracked. User-uploaded tables are not part of source.
        if name.startswith('data/') and name not in snapshots[head]:
            continue
        path = ROOT / name
        if path.is_file():
            local[name] = normalize(name, path.read_bytes())
    merged = {}
    for name in sorted(set(ancestor) | set(upstream) | set(local)):
        content = merge_file(name, ancestor.get(name), local.get(name), upstream.get(name))
        if content is not None:
            if name.endswith('.py'):
                ast.parse(content.decode('utf-8'), filename=name)
            merged[name] = content
    required = ['app/mobile_capture.py', 'app/assets/mobile_capture.js', 'scripts/colab_validation.py',
                'validation/requirements-colab.txt', 'docs/VALIDATION_COLAB.md']
    if any(name not in merged for name in required):
        raise ValueError('검증용 파일이 누락됐어요. 빌더/실행 도구/문서를 함께 두세요.')
    manifest = {'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'master_commit': master, 'local_head': head, 'merge_base': base,
                'fashn_commit': FASHN_COMMIT,
                'local_changes': [name for name in sorted(set(ancestor) | set(local))
                                  if ancestor.get(name) != local.get(name)],
                'files': {name: hashlib.sha256(data).hexdigest() for name, data in merged.items()}}
    folder = Path(output) / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    bundle = folder / 'FitCheck_GPU_validation.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in merged.items():
            archive.writestr('fitcheck/' + name, data)
        archive.writestr('fitcheck/validation_manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    nb = folder / 'FitCheck_GPU_validation.ipynb'
    nb.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    (folder / '먼저_읽어주세요.md').write_bytes(merged['docs/VALIDATION_COLAB.md'])
    checksum = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (folder / 'bundle_sha256.txt').write_text(checksum + '  ' + bundle.name + '\n', encoding='utf-8')
    print(json.dumps({'folder': str(folder), 'zip': str(bundle), 'notebook': str(nb),
                      'master_commit': master, 'files': len(merged), 'sha256': checksum}, ensure_ascii=False, indent=2))
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master-ref', default='origin/master')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/colab_validation')
    args = parser.parse_args()
    build(args.master_ref, args.output)


if __name__ == '__main__':
    main()
