"""Gradio의 QR 연결 화면과 브라우저 안에서 동작하는 모바일 카메라.

QR 발급/접속, 촬영, 타이머, 미리보기, 서버 전송과 기존 자세 검사.
검사된 사진과 결과를 연결된 PC의 인물 사진/검사 결과 칸에 한 번 전달한다.
"""
import base64
import html
import io
import hashlib
import hmac
from pathlib import Path
import secrets
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from capture_sessions import CaptureSessionError, CaptureSessions
from capture_photo import CapturePhotoError, inspect_capture, jpeg_bytes, review_result


ASSETS = Path(__file__).with_name('assets')


def capture_base_url(demo):
    """외부 터널 주소가 설정되면 QR도 같은 주소를 사용한다. Gradio 자체 주소는 유지한다."""
    return getattr(demo, 'capture_public_url', None) or demo.share_url or demo.local_url


def capture_url(base_url, token):
    """현재 앱 경로를 유지한다. 실제 휴대폰은 HTTPS, 개발용 PC는 localhost를 허용한다."""
    parts = urlsplit(base_url or '')
    local = parts.hostname in ('localhost', '127.0.0.1', '::1')
    if (not parts.hostname or parts.username or parts.password
            or parts.scheme not in ('https', 'http') or (parts.scheme == 'http' and not local)):
        raise ValueError('휴대폰에서 열 수 있는 HTTPS 공유 주소가 필요해요.')
    query = [(k, v) for k, v in parse_qsl(parts.query) if k not in ('mode', 'token')]
    query.extend((('mode', 'capture'), ('token', token)))
    return urlunsplit((parts.scheme, parts.netloc, parts.path or '/', urlencode(query), ''))


def qr_panel(url, expires_in):
    """외부 QR 서비스에 연결 코드를 보내지 않고 SVG를 서버 안에서 생성한다."""
    import qrcode
    from qrcode.image.svg import SvgPathImage

    output = io.BytesIO()
    qrcode.make(url, image_factory=SvgPathImage, border=4).save(output)
    encoded = base64.b64encode(output.getvalue()).decode('ascii')
    local = urlsplit(url).hostname in ('localhost', '127.0.0.1', '::1')
    note = ('현재 주소는 이 PC에서만 열 수 있어요. 휴대폰에서는 HTTPS 공유 링크가 필요해요.'
            if local else '휴대폰 카메라로 QR을 스캔해 주세요.')
    return (
        '<div class="fc-capture-qr" style="padding:20px;border:1px solid #ddd;text-align:center">'
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="휴대폰 촬영 페이지 QR 코드" '
        'style="width:240px;max-width:100%;background:white;padding:8px;margin:auto" />'
        f'<p>{note}</p><p>연결 유효시간: {int(expires_in // 60)}분 · 새 QR을 만들면 이전 연결은 종료돼요.</p>'
        f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
        '촬영 화면 열기</a></div>'
    )


class MobileCapture:
    def __init__(self, base_url, sessions=None):
        self.base_url = base_url
        self.sessions = sessions if sessions is not None else CaptureSessions()
        self._client_secret = secrets.token_bytes(32)

    def client_ticket(self, client_id):
        # Only this server can issue a resumable anonymous identity. A supplied client ID
        # alone is never accepted as proof that the browser owns an existing connection.
        payload = base64.urlsafe_b64encode(f'{int(time.time())}:{client_id}'.encode()).decode()
        signature = hmac.new(self._client_secret, payload.encode(), hashlib.sha256).hexdigest()
        return payload + '.' + signature

    def restore_client(self, ticket):
        if not isinstance(ticket, str) or len(ticket) > 256:
            raise ValueError('invalid client ticket')
        try:
            payload, signature = ticket.split('.')
            expected = hmac.new(self._client_secret, payload.encode(), hashlib.sha256).hexdigest()
            if not signature.isascii() or not hmac.compare_digest(signature, expected):
                raise ValueError('invalid signature')
            issued, client_id = base64.urlsafe_b64decode(payload).decode().split(':', 1)
            if not 0 <= time.time() - int(issued) <= 3600 or not client_id:
                raise ValueError('expired client ticket')
            return client_id
        except (ValueError, UnicodeError) as error:
            raise ValueError('invalid client ticket') from error

    def issue(self, client_id, old_token):
        """client_id/old_token은 브라우저 폼이 아니라 Gradio의 서버 측 State에서 받는다."""
        # 주소/패키지 문제로 기존 연결을 취소하지 않도록 먼저 확인한다.
        import qrcode  # noqa: F401
        capture_url(self.base_url(), 'validation')
        ticket = self.sessions.create(client_id)
        try:
            panel = qr_panel(capture_url(self.base_url(), ticket.token), ticket.expires_in)
        except Exception:
            self.sessions.cancel(ticket.token, client_id)
            raise
        return ticket.token, panel

    def cancel(self, client_id, token):
        if token:
            self.sessions.cancel(token, client_id)
        return None, ''

    def receive(self, client_id, token):
        """발급한 PC만 검사된 사진/가이드를 준비한다. 표시 확인까지 서버에 유지한다."""
        from PIL import Image

        if not token:
            return None
        result = self.sessions.peek_result(token, client_id)
        if result is None:
            return None
        with Image.open(io.BytesIO(result.photo)) as image:
            person = image.convert('RGB')
        guide = None
        if result.guide is not None:
            with Image.open(io.BytesIO(result.guide)) as image:
                guide = image.convert('RGB')
        return person, guide, result.review, result.delivery_id

    def connection_status(self, client_id, token, include_review=False):
        result = {'kind': 'connection_status'}
        try:
            status, review, guide = self.sessions.mobile_report(token, client_id)
            result.update(state=status.state, expires_in=status.expires_in,
                          delivery_id=status.delivery_id, request_id=status.request_id)
            if include_review and review is not None:
                result.update(review=review, guide=('data:image/jpeg;base64,' + base64.b64encode(guide).decode('ascii'))
                              if guide else None)
            return result
        except CaptureSessionError as error:
            return dict(result, state='closed', message=str(error))

    def enter(self, query, client_id):
        """일반 접속/QR 접속을 구분한다. 잘못된 QR에는 카메라를 켤 수 없는 안내를 준다."""
        if query.get('mode') != 'capture':
            return False, {'active': False}
        try:
            status = self.sessions.connect(query.get('token', ''), client_id)
        except CaptureSessionError as error:
            return True, {'active': False, 'message': str(error)}
        if status.state in ('ready', 'delivered'):
            return True, {'active': True, 'connected': True, 'state': status.state,
                          'expires_in': status.expires_in,
                          'message': '이미 사진이 전송됐어요. PC 등록 상태를 확인하고 있어요.'}
        return True, {'active': True, 'connected': True, 'state': status.state, 'expires_in': status.expires_in}

    def submit(self, token, client_id, data_url, request_id, replaces=None):
        """연결 소유권을 검사 전/후 확인한다. 클라이언트의 통과 여부는 사용하지 않는다."""
        result = {'kind': 'photo_result', 'request_id': request_id}
        claimed = False
        try:
            claimed, status = self.sessions.begin_submission(token, client_id, request_id, replaces)
            if status.state in ('ready', 'delivered'):
                # 응답 유실 후 재전송되어도 이미 저장한 사진을 교체하거나 재검사하지 않는다.
                return dict(result, outcome='accepted', message='이미 검사한 사진이 전송됐어요.',
                            already_ready=True, delivered=status.state == 'delivered',
                            expires_in=status.expires_in, delivery_id=status.delivery_id, guide=None)
            if not claimed:
                return dict(result, outcome='processing', message='사진을 검사하고 있어요. 결과를 확인 중이에요.',
                            expires_in=status.expires_in, guide=None)
            inspection = inspect_capture(data_url)
            review = review_result(inspection)
            guide = jpeg_bytes(inspection.guide) if inspection.guide is not None else None
            # 검사 중 취소/만료/재발급됐으면 판정 결과와 무관하게 연결 종료 안내를 우선한다.
            status = self.sessions.mobile_status(token, client_id)
            if review['outcome'] == 'accepted':
                status = self.sessions.submit_photo(token, client_id, jpeg_bytes(inspection.image), review, guide,
                                                    request_id=request_id, replaces=replaces)
            return dict(result, **review, expires_in=status.expires_in,
                        delivery_id=status.delivery_id,
                        guide=('data:image/jpeg;base64,' + base64.b64encode(guide).decode('ascii')) if guide else None)
        except CaptureSessionError as error:
            if error.code == 'already_submitted':
                return dict(result, outcome='accepted', already_ready=True,
                            message='이미 검사한 사진이 전송됐어요.', guide=None)
            return dict(result, outcome='closed', message=str(error), guide=None)
        except CapturePhotoError as error:
            return dict(result, outcome='invalid', message=str(error), guide=None)
        except Exception:
            # 내부 경로/모델 예외 내용을 사용자에게 노출하지 않고 재시도를 허용한다.
            return dict(result, outcome='unavailable', message='사진 검사를 완료하지 못했어요. 잠시 후 다시 시도해 주세요.',
                        guide=None)
        finally:
            if claimed:
                self.sessions.end_submission(token, client_id, request_id)


def add_mobile_camera():
    import gradio as gr
    return gr.HTML(
        value={'active': False},
        html_template=(ASSETS / 'mobile_capture.html').read_text(encoding='utf-8'),
        css_template=(ASSETS / 'mobile_capture.css').read_text(encoding='utf-8'),
        js_on_load=(ASSETS / 'mobile_capture.js').read_text(encoding='utf-8'),
        head='''<style>
            body.fc-capture-page .gradio-container { padding: 12px !important; }
            body.fc-capture-page .gradio-container > .main { padding: 0 !important; }
            body.fc-capture-page #fc-mobile-panel { background: transparent !important;
                border: 0 !important; padding: 0 !important; box-shadow: none !important; }
            body.fc-capture-page #fc-mobile-panel .styler { background: transparent !important; }
            body.fc-capture-page #fc-mobile-camera .html-container { padding: 0 !important; }
            body.fc-capture-page footer { display: none !important; }
        </style>''',
        apply_default_css=False, elem_id='fc-mobile-camera', padding=False,
    )


class MobileCaptureUI:
    """PC 사진 탭의 QR 버튼과 같은 앱의 모바일 촬영 모드를 연결한다."""

    def __init__(self, demo):
        import gradio as gr
        self.demo = demo
        self.controller = MobileCapture(lambda: capture_base_url(demo))
        # 서버 측 State. 값은 첫 load에서 초기화하며 URL/폼에서는 받지 않는다.
        self.client_state = gr.State(value=None)
        self.token_state = gr.State(value=None)
        with gr.Group(visible=False, elem_id='fc-mobile-panel') as self.mobile_group:
            self.camera = add_mobile_camera()

    def bind(self, main_header, steps):
        import gradio as gr

        def view(client_id, query, restored=False):
            mobile, config = self.controller.enter(query, client_id)
            token = query.get('token') if mobile and config.get('connected') else None
            panel = ''
            if not mobile:
                token = self.controller.sessions.owner_token(client_id)
                if token:
                    status = self.controller.sessions.status(token, client_id)
                    panel = qr_panel(capture_url(self.controller.base_url(), token), status.expires_in)
            config.update(client_ticket=self.controller.client_ticket(client_id), restored=restored)
            return (client_id, token, gr.update(visible=not mobile), gr.update(visible=not mobile),
                    gr.update(visible=mobile), config, gr.update(active=bool(token) and not mobile), panel,
                    {'client_ticket': config['client_ticket'], 'restored': restored},
                    *[gr.update(interactive=restored and not mobile) for _ in self.pc_buttons])

        def enter(client_id, request: gr.Request):
            return view(client_id or secrets.token_urlsafe(32), dict(request.query_params), restored=bool(client_id))

        def restore(client_id, event: gr.EventData, request: gr.Request):
            payload = event._data if isinstance(event._data, dict) else {}
            try:
                client_id = self.controller.restore_client(payload.get('client_ticket'))
            except ValueError:
                client_id = client_id or secrets.token_urlsafe(32)
            return view(client_id, dict(request.query_params), restored=True)

        view_outputs = [self.client_state, self.token_state, main_header, steps, self.mobile_group,
                        self.camera, self.pc_timer, self.qr_out, self.pc_receipt, *self.pc_buttons]

        self.demo.load(enter, inputs=[self.client_state],
                       outputs=view_outputs,
                       show_progress='hidden', queue=False, api_visibility='private')
        self.camera.restore_client(restore, inputs=[self.client_state], outputs=view_outputs,
                                   show_progress='hidden', api_visibility='private', queue=False)
        self.pc_receipt.restore_client(restore, inputs=[self.client_state], outputs=view_outputs,
                                       show_progress='hidden', api_visibility='private', queue=False)

        def submit(client_id, token, event: gr.EventData):
            payload = event._data if isinstance(event._data, dict) else {}
            request_id = payload.get('request_id')
            if not isinstance(request_id, str) or not 1 <= len(request_id) <= 64:
                return gr.skip()
            return self.controller.submit(token, client_id, payload.get('image'), request_id,
                                          payload.get('replaces'))

        self.camera.submit_photo(submit, inputs=[self.client_state, self.token_state], outputs=[self.camera],
                                 show_progress='hidden', api_visibility='private',
                                 concurrency_limit=2, concurrency_id='capture_photo_check')

        def connection_status(client_id, token, event: gr.EventData):
            payload = event._data if isinstance(event._data, dict) else {}
            return self.controller.connection_status(client_id, token, payload.get('include_review') is True)

        self.camera.connection_status(connection_status, inputs=[self.client_state, self.token_state],
                                      outputs=[self.camera], show_progress='hidden', api_visibility='private',
                                      concurrency_limit=4, trigger_mode='once')

    def pc_controls(self, person_in, guide_out, status_out, section_out, inspect_person, render_review):
        import gradio as gr
        with gr.Column(elem_id='fc-capture-card', min_width=0):
            gr.HTML('''<div class="fc-capture-intro">
                <span class="fc-capture-icon" aria-hidden="true">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"
                         stroke-linecap="round" stroke-linejoin="round">
                        <rect x="6.5" y="2.5" width="11" height="19" rx="2.5"/>
                        <path d="M10 5h4M11 18.5h2"/>
                        <path d="M10 10h1v1h-1zM13 10h1v1h-1zM10 13h1v1h-1zM13 13h1v1h-1z"/>
                    </svg>
                </span>
                <div class="fc-capture-copy">
                    <h3>전신 사진이 없다면?</h3>
                    <p>휴대폰으로 촬영하고, PC에서 바로 확인하세요.</p>
                </div>
            </div>''', padding=False)
            with gr.Row(elem_classes='fc-capture-actions'):
                issue_btn = gr.Button('휴대폰으로 촬영하기', variant='primary', interactive=False,
                                      elem_id='fc-capture-start', min_width=200)
                cancel_btn = gr.Button('촬영 연결 취소', variant='secondary', interactive=False,
                                       elem_id='fc-capture-cancel', scale=0, min_width=130)
            qr_out = gr.HTML('', elem_id='fc-capture-connection', padding=False)
        self.pc_buttons = [issue_btn, cancel_btn]
        timer = gr.Timer(1, active=False)
        self.qr_out, self.pc_timer = qr_out, timer
        delivery_state = gr.State(value=None)
        receipt = gr.HTML(value={}, html_template='<span hidden></span>',
                          js_on_load=(ASSETS / 'pc_capture_receipt.js').read_text(encoding='utf-8'),
                          apply_default_css=False, padding=False, elem_id='fc-capture-receipt')
        self.pc_receipt = receipt
        # Serialize PC updates, reissues, cancellation and manual input.
        events = dict(show_progress='hidden', api_visibility='private',
                      concurrency_id='capture_pc_update', concurrency_limit=1)

        def issue(client_id, token):
            try:
                new_token, panel = self.controller.issue(client_id, token)
                return new_token, panel, gr.update(active=True), None, {}
            except (CaptureSessionError, ValueError) as error:
                raise gr.Error(str(error)) from error
            except ImportError as error:
                raise gr.Error('QR 기능 준비가 필요해요. 실행 환경에 qrcode를 설치해 주세요.') from error

        def cancel(client_id, token):
            self.controller.cancel(client_id, token)
            return None, '', gr.update(active=False), None, {}

        def poll(client_id, token):
            if not token:
                return gr.skip(), gr.skip(), gr.update(active=False), *[gr.skip() for _ in range(6)]
            try:
                received = self.controller.receive(client_id, token)
            except CaptureSessionError as error:
                return (None, f'<p role="status">{html.escape(str(error))}</p>',
                        gr.update(active=False), *[gr.skip() for _ in range(4)], None, {})
            except Exception:
                return (gr.skip(), '<p role="status">사진을 받지 못했어요. 자동으로 다시 확인해요.</p>',
                        gr.update(active=True), *[gr.skip() for _ in range(6)])
            if received is None:
                return tuple(gr.skip() for _ in range(9))
            person, guide, review, delivery_id = received
            note, header = render_review(review)
            pending = {'token': token, 'delivery_id': delivery_id}
            return (gr.skip(), '<p role="status">사진과 검사 결과를 받았어요. 화면에 표시하고 있어요.</p>',
                    gr.update(active=True), person, guide, note, header, pending, {'delivery_id': delivery_id})

        def acknowledge(client_id, token, pending, event: gr.EventData):
            payload = event._data if isinstance(event._data, dict) else {}
            if (not pending or pending.get('token') != token
                    or payload.get('delivery_id') != pending.get('delivery_id')):
                return tuple(gr.skip() for _ in range(9))
            try:
                self.controller.sessions.acknowledge(token, client_id, pending['delivery_id'])
            except CaptureSessionError:
                return tuple(gr.skip() for _ in range(9))
            return (gr.skip(), '<p role="status">휴대폰 사진과 검사 결과를 PC에 반영했어요.</p>',
                    gr.update(active=True), *[gr.skip() for _ in range(4)], None, {})

        def manual_input(client_id, token, person):
            self.controller.cancel(client_id, token)
            note, guide, header = inspect_person(person)
            # The browser already holds the selected file. Writing it back here can
            # erase a newer selection while a clear/upload event is still queued.
            return None, '', gr.update(active=False), gr.skip(), guide, note, header, None, {}

        inputs = [self.client_state, self.token_state]
        controls = [self.token_state, qr_out, timer, delivery_state, receipt]
        outputs = [self.token_state, qr_out, timer, person_in, guide_out, status_out, section_out, delivery_state, receipt]
        issue_btn.click(issue, inputs, controls, **events)
        cancel_btn.click(cancel, inputs, controls, **events)
        timer.tick(poll, inputs, outputs, trigger_mode='once', **events)
        receipt.delivery_ack(acknowledge, inputs + [delivery_state], outputs, **events)
        # input/clear are user actions. change would also fire on a received phone photo,
        # re-run inference and overwrite the already cached review.
        gr.on([person_in.input, person_in.clear], manual_input,
              inputs + [person_in], outputs, trigger_mode='always_last', **events)
        return qr_out
