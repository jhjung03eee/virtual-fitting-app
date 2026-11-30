"""Uploaded-source GPU validation. No app clone/pull, mock engine or GitHub push.

Run each command in a fresh process so pip changes do not leave stale imports in
the Colab kernel. Reports contain environment/check results, never input photos.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def safe_relative(name):
    if not isinstance(name, str) or '\\' in name or ':' in name:
        raise ValueError('Invalid bundle path')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or not path.parts or str(path) != name:
        raise ValueError('Invalid bundle path')
    return path


def verify_bundle(root=ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / 'validation_manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 1 or not manifest.get('files'):
        raise ValueError('검증 패키지 manifest를 확인하세요.')
    for name, expected in manifest['files'].items():
        relative = safe_relative(name)
        path = root.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Bundle file is outside its root')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'검증본 파일이 바뀌었거나 누락됐어요: {name}')
    return manifest


def save_report(name, data):
    directory = ROOT / '.validation'
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


MANUAL_CHECKS = {'qr_camera', 'pc_photo_and_review', 'photo_replacement',
                 'size_recommendation', 'actual_tryon', 'error_recovery'}


def validation_status(evidence, manual):
    """A successful setup or an ngrok run cannot count as a full Gradio pass."""
    launch, sharing = evidence.get('launch', {}), evidence.get('sharing', {})
    if (set(manual) != MANUAL_CHECKS or not all(value is True for value in manual.values())
            or evidence.get('environment', {}).get('status') != 'passed'
            or launch.get('status') != 'ready_for_manual_test' or launch.get('real_engine_loaded') is not True
            or sharing.get('status') != 'passed' or launch.get('mode') != sharing.get('mode')):
        return 'pending'
    if launch['mode'] == 'gradio' and sharing.get('gradio_transport_verified') is True:
        return 'passed_gradio'
    return 'passed_ngrok_only' if launch['mode'] == 'ngrok' else 'pending'


def runtime():
    return json.loads((ROOT / '.validation/runtime.json').read_text(encoding='utf-8'))


def environment():
    config = runtime()
    return dict(os.environ, FASHN_REPO=config['fashn_repo'], FASHN_WEIGHTS=config['weights'],
                VFA_SCRATCH=str(ROOT.parent / 'scratch'), MPLBACKEND='Agg',
                PYTHONUNBUFFERED='1', FITCHECK_COMPILE='1')


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU가 없어요. Colab 런타임 유형을 T4 GPU로 바꾸세요. TPU는 사용할 수 없어요.')
    return {'name': torch.cuda.get_device_name(0), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'memory_bytes': torch.cuda.get_device_properties(0).total_memory}


def install():
    manifest = verify_bundle()
    require_gpu()
    dependencies = ROOT.parent / 'dependencies'
    dependencies.mkdir(exist_ok=True)
    revision = manifest['fashn_commit']
    repo = dependencies / ('fashn-' + revision[:12])
    if not repo.exists():
        subprocess.run(['git', 'clone', '--quiet', 'https://github.com/fashn-AI/fashn-vton-1.5.git', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'checkout', '--quiet', '--detach', revision], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', str(repo), '-r',
                    str(ROOT / 'validation/requirements-colab.txt')], check=True)
    save_report('runtime.json', {'fashn_repo': str(repo), 'weights': str(dependencies / 'weights')})
    print('의존성 설치 완료. 앱 소스는 업로드한 ZIP을 그대로 사용합니다.', flush=True)


def public_url(demo, mode, port):
    if mode == 'gradio':
        if not demo.share_url:
            raise RuntimeError('Gradio 공유 주소 생성 실패. 인증서/공유 서버 문제를 확인하세요. '
                               'ngrok을 선택하면 전체 기능은 검사할 수 있지만 Gradio 공유 경로는 미검증으로 남습니다.')
        return demo.share_url, None
    from ngrok_link import NgrokLink, prepare_ngrok
    link = NgrokLink(prepare_ngrok(interactive=False))
    demo.capture_public_url = link.start(port)
    return demo.capture_public_url, link


def probe(mode, port):
    """Test HTTPS sharing before downloading weights / loading GPU models."""
    verify_bundle()
    import gradio as gr
    marker = 'FitCheck uploaded-source sharing probe'
    with gr.Blocks() as demo:
        gr.HTML(marker)
    link = None
    try:
        demo.launch(server_name='127.0.0.1', server_port=port, share=mode == 'gradio',
                    prevent_thread_lock=True, quiet=True)
        url, link = public_url(demo, mode, port)
        request = urllib.request.Request(url.rstrip('/') + '/config', headers={'ngrok-skip-browser-warning': '1'})
        with urllib.request.urlopen(request, timeout=30) as response:
            config = json.load(response)
        if not any(component.get('props', {}).get('value') == marker for component in config.get('components', [])):
            raise RuntimeError('공개 주소가 현재 검증 앱으로 연결되지 않았어요.')
        save_report('sharing.json', {'status': 'passed', 'mode': mode,
                                    'gradio_transport_verified': mode == 'gradio'})
        print(f'HTTPS 공유 연결 확인 완료 ({mode}). GPU 모델 준비로 진행하세요.', flush=True)
    except Exception:
        save_report('sharing.json', {'status': 'failed', 'mode': mode, 'gradio_transport_verified': False})
        raise
    finally:
        demo.close()
        if link:
            link.close()


def download_weights():
    verify_bundle()
    config = runtime()
    subprocess.run([sys.executable, str(Path(config['fashn_repo']) / 'scripts/download_weights.py'),
                    '--weights-dir', config['weights']], env=environment(), check=True)


def check():
    manifest = verify_bundle()
    save_report('environment.json', {'status': 'checking', 'real_tryon_verified': False})
    os.environ.update(environment())
    gpu = require_gpu()
    packages = ['gradio', 'qrcode', 'mediapipe', 'scikit-image', 'easyocr', 'torch', 'torchvision']
    versions = {name: importlib.metadata.version(name) for name in packages}
    import gradio
    import mediapipe  # noqa: F401
    import skimage  # noqa: F401
    import easyocr  # noqa: F401
    if versions['gradio'] != '6.30.0':
        raise RuntimeError('검증 노트북에서 Gradio 6.30.0을 설치한 뒤 다시 실행하세요.')
    import torchvision  # noqa: F401
    from fashn_vton import TryOnPipeline  # noqa: F401
    config = runtime()
    for name in ('model.safetensors', 'dwpose/yolox_l.onnx', 'dwpose/dw-ll_ucoco_384.onnx'):
        if not (Path(config['weights']) / name).is_file():
            raise RuntimeError(f'가중치가 없어요. 가중치 셀을 다시 실행하세요: {name}')
    for name in manifest['files']:
        if name.endswith('.py'):
            ast.parse((ROOT / name).read_text(encoding='utf-8'), filename=name)
    # Real CPU MediaPipe execution/download, not a mocked landmark result.
    sys.path.insert(0, str(ROOT / 'app'))
    import numpy as np
    from body_measure import _run_pose
    _run_pose(np.zeros((400, 300, 3), dtype=np.uint8))
    result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'],
                            cwd=ROOT, env=environment(), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    save_report('environment.json', {'status': 'passed' if result.returncode == 0 else 'failed',
                                   'gpu': gpu, 'packages': versions, 'source_files': len(manifest['files']),
                                   'real_tryon_verified': False})
    (ROOT / '.validation/unittest.txt').write_text(result.stdout, encoding='utf-8')
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError('단위 검사 실패. 앱을 실행하기 전에 위 오류를 확인하세요.')
    frozen = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (ROOT / '.validation/pip-freeze.txt').write_text(frozen, encoding='utf-8')
    print('GPU/의존성/파일/MediaPipe/단위 검사 완료. 실제 합성과 모바일 조작 검증은 다음 셀에서 진행합니다.', flush=True)


def serve(mode, port):
    verify_bundle()
    save_report('launch.json', {'status': 'starting', 'mode': mode, 'real_engine_loaded': False,
                               'full_flow_verified': False})
    os.environ.update(environment())
    gpu = require_gpu()
    checked = ROOT / '.validation/environment.json'
    if not checked.is_file() or json.loads(checked.read_text(encoding='utf-8'))['status'] != 'passed':
        raise RuntimeError('환경 및 단위 검사 셀을 먼저 통과해야 해요.')
    sys.path.insert(0, str(ROOT / 'app'))
    import gradio_app as app
    import fashn_core
    if app.try_on is not fashn_core.try_on:
        raise RuntimeError('실제 FASHN 엔진이 연결되지 않았어요.')
    print('실제 FASHN 모델 로딩 중… (미리보기 대체 엔진 사용 안 함)', flush=True)
    started = time.monotonic()
    pipeline = app.load_models()
    if not type(pipeline).__module__.startswith('fashn_vton') or pipeline.device.type != 'cuda':
        raise RuntimeError('FASHN 모델이 CUDA GPU에서 로드되지 않았어요.')
    warmup_seconds = app.warmup()
    ocr_problem = app.prepare_readers()
    if ocr_problem:
        print('치수표 OCR 준비 안내:', ocr_problem, flush=True)
    demo, link = app.demo, None
    try:
        options = dict(app.STYLE) if app.GRADIO6 else {}
        demo.queue().launch(server_name='127.0.0.1', server_port=port, share=mode == 'gradio',
                            prevent_thread_lock=True, show_error=True, **options)
        url, link = public_url(demo, mode, port)
        save_report('launch.json', {'status': 'ready_for_manual_test', 'mode': mode, 'gpu': gpu,
                                   'real_engine_loaded': True, 'warmup_seconds': warmup_seconds,
                                   'startup_seconds': round(time.monotonic() - started, 1),
                                   'full_flow_verified': False})
        print('\nPC와 휴대폰 검증 주소:', url, flush=True)
        print('QR → 촬영 → PC 자동 등록 → 사진 교체 → 사이즈 추천 → 실제 합성을 확인하세요.', flush=True)
        print('검증이 끝나면 이 셀을 중지하고 마지막 결과 기록 셀을 실행하세요.', flush=True)
        demo.block_thread()
    finally:
        demo.capture_public_url = None
        demo.close()
        if link:
            link.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'install', 'probe', 'weights', 'check', 'serve'])
    parser.add_argument('--mode', choices=['gradio', 'ngrok'], default='gradio')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    if args.command == 'verify':
        manifest = verify_bundle()
        print(f"업로드 수정본 확인: master {manifest['master_commit'][:8]}, {len(manifest['files'])}개 파일")
    elif args.command == 'probe':
        probe(args.mode, args.port + 1)
    elif args.command == 'serve':
        serve(args.mode, args.port)
    else:
        {'install': install, 'weights': download_weights, 'check': check}[args.command]()


if __name__ == '__main__':
    main()
