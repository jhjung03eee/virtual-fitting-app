"""Launch the real Gradio app through its default share server or optional ngrok."""
from pathlib import Path
import sys
from urllib.parse import urlsplit


def run_server(demo, style=None, mode='gradio', port=None, ngrok_config=None):
    if mode not in ('gradio', 'ngrok'):
        raise ValueError('공유 방식은 gradio 또는 ngrok을 선택하세요.')
    link = None
    if mode == 'ngrok':
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from ngrok_link import NgrokLink, prepare_ngrok
        link = NgrokLink(ngrok_config if ngrok_config is not None else prepare_ngrok(interactive=False))
    options = dict(share=mode == 'gradio', show_error=True,
                   prevent_thread_lock=True, **(style or {}))
    if port is not None:
        options['server_port'] = port
    try:
        # Gradio 6 removed show_api. Preserve the existing older-version path.
        try:
            _, local_url, share_url = demo.queue().launch(show_api=False, **options)
        except TypeError as error:
            if 'show_api' not in str(error):
                raise
            _, local_url, share_url = demo.queue().launch(**options)
        if link is not None:
            port = urlsplit(local_url).port
            if port is None:
                raise ValueError('Gradio 로컬 포트를 확인하지 못했어요.')
            share_url = link.start(port)
            # The QR uses the same public address as the PC, regardless of tunnel.
            demo.capture_public_url = share_url
        print('=' * 60, flush=True)
        print('로컬 주소 :', local_url, flush=True)
        print('공개 링크 :', share_url or '(생성 실패 — 아래 안내 참고)', flush=True)
        print('=' * 60, flush=True)
        if not share_url:
            print('Gradio 공유 링크를 만들지 못했어요. 노트북 실행 셀의 공유 방식을 ngrok으로 바꿀 수 있어요.\n'
                  'Colab PC 화면만 보려면 아래 셀을 사용할 수 있어요:\n'
                  '    from google.colab.output import eval_js\n'
                  '    print(eval_js("google.colab.kernel.proxyPort(7860)"))', flush=True)
        demo.block_thread()
    except KeyboardInterrupt:
        pass
    finally:
        demo.capture_public_url = None
        try:
            if link is not None:
                link.close()
        finally:
            demo.close()
