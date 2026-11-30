"""가상 카메라/포즈 서버에서 네트워크 실패와 중복 전달 복구를 검증한다.

python scripts/check_mobile_capture_browser.py --serve-fixture --port 7875
python scripts/check_capture_recovery_browser.py --url http://127.0.0.1:7875
"""
import argparse
from pathlib import Path
import hashlib

from playwright.sync_api import sync_playwright, expect

from check_mobile_capture_browser import FAKE_CAMERA, open_page, read_photo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:7875')
    parser.add_argument('--chrome', default=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / 'outputs'
    output.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome, headless=True,
                                     args=['--autoplay-policy=no-user-gesture-required'])
        pc = browser.new_page(viewport={'width': 1280, 'height': 1000})
        open_page(pc, args.url)
        dependencies = pc.evaluate('window.gradio_config.dependencies')
        submit_id = next(dep['id'] for dep in dependencies if dep['api_name'] == 'submit')
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        link = pc.get_by_role('link', name='촬영 화면 열기', exact=True)
        expect(link).to_be_visible(timeout=20000)
        old_url = link.get_attribute('href')
        context = browser.new_context(viewport={'width': 390, 'height': 844}, is_mobile=True, has_touch=True)
        context.add_init_script(FAKE_CAMERA)
        phone = context.new_page()
        open_page(phone, old_url)
        camera = phone.locator('#fc-mobile-camera')
        start = camera.get_by_role('button', name='카메라 켜기', exact=True)
        expect(start).to_be_enabled(timeout=20000)
        phone.evaluate("window.cameraColor = '#20c060'; window.cameraError = 'NotAllowedError'")
        start.click()
        expect(camera.locator('[data-role=recovery]')).to_contain_text('카메라 권한')
        phone.evaluate('window.cameraError = null')
        start.click()
        capture = camera.locator('[data-action=capture]')
        expect(capture).to_be_enabled()
        capture.click()
        preview = camera.locator('[data-role=preview]')
        expect(preview).to_be_visible()
        original = hashlib.sha256(read_photo(phone).tobytes()).hexdigest()
        use = camera.locator('[data-action=use]')
        phone.reload(wait_until='domcontentloaded')
        expect(preview).to_be_visible(timeout=20000)
        assert hashlib.sha256(read_photo(phone).tobytes()).hexdigest() == original
        expect(use).to_be_enabled()

        # Offline/online retains the captured photo and restores the upload control.
        context.set_offline(True)
        expect(use).to_be_disabled()
        expect(camera.locator('[data-role=recovery]')).to_contain_text('인터넷 연결이 끊겼어요')
        assert hashlib.sha256(read_photo(phone).tobytes()).hexdigest() == original
        context.set_offline(False)
        expect(use).to_be_enabled(timeout=15000)

        # Drop the first upload before it reaches Python. The same request ID/photo is retried.
        requests, dropped = [], []

        def upload_route(route):
            payload = route.request.post_data_json
            if payload.get('fn_index') == submit_id:
                requests.append(payload.get('event_data', {}).get('request_id'))
                if not dropped:
                    dropped.append(True)
                    route.abort('failed')
                    return
            route.continue_()

        context.route('**/gradio_api/queue/join*', upload_route)
        phone.clock.install()
        with phone.expect_request(lambda request: request.method == 'POST'
                                  and request.url.split('?')[0].endswith('/queue/join')
                                  and request.post_data_json.get('fn_index') == submit_id):
            use.click()
        expect(use).to_be_disabled()
        phone.clock.fast_forward(21000)
        expect(use).to_be_enabled()
        expect(use).to_have_text('사진 전송 다시 시도')
        expect(preview).to_be_visible()
        assert hashlib.sha256(read_photo(phone).tobytes()).hexdigest() == original

        # Hold PC image loading: the server must keep the result until the browser confirms it.
        blocked = []

        def image_route(route):
            blocked.append(route.request.url)
            route.abort('failed')

        pc.route('**/gradio_api/file=*', image_route)
        use.click()
        expect(use).to_have_text('전송 완료', timeout=20000)
        expect(pc.locator('#fc-capture-connection')).to_contain_text('화면에 표시', timeout=20000)
        assert blocked
        assert len(requests) == 2 and requests[0] and requests[0] == requests[1], requests
        expect(link).to_have_count(0)
        pc.reload(wait_until='domcontentloaded')
        expect(pc.locator('#fc-capture-connection')).to_contain_text('화면에 표시', timeout=20000)
        phone.clock.fast_forward(4000)
        expect(camera.locator('[data-role=status]')).to_contain_text('등록하고', timeout=15000)
        pc.unroute('**/gradio_api/file=*', image_route)
        expect(pc.locator('#fc-capture-connection')).to_contain_text('PC에 반영', timeout=15000)
        phone.clock.fast_forward(4000)
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=15000)
        expect(preview).to_be_visible()
        source = pc.locator('#fc-person-photo img').get_attribute('src')
        expect(pc.get_by_role('button', name='사진 수신 다시 확인', exact=True)).to_have_count(0)
        assert pc.locator('#fc-person-photo img').get_attribute('src') == source
        expect(pc.locator('#fc-photo-guide img')).to_be_visible()
        pc.screenshot(path=str(output / 'capture_recovery_pc.png'), full_page=True)

        # An already open camera sees cancellation/reissue, keeps the local JPEG, then a new QR works.
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        expect(link).to_be_visible(timeout=20000)
        cancelled_url = link.get_attribute('href')
        second = context.new_page()
        open_page(second, cancelled_url)
        second_camera = second.locator('#fc-mobile-camera')
        second.get_by_role('button', name='카메라 켜기', exact=True).click()
        expect(second_camera.locator('[data-action=capture]')).to_be_enabled()
        second_camera.locator('[data-action=capture]').click()
        expect(second_camera.locator('[data-role=preview]')).to_be_visible()
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        expect(link).to_be_visible(timeout=20000)
        expect(second_camera.locator('[data-role=status]')).to_contain_text('종료', timeout=15000)
        expect(second_camera.locator('[data-action=use]')).to_be_disabled()
        expect(second_camera.locator('[data-role=preview]')).to_be_visible()
        expect(second_camera.locator('[data-role=recovery]')).to_contain_text('새 QR')
        second.screenshot(path=str(output / 'capture_recovery_phone.png'), full_page=True)

        fresh = context.new_page()
        open_page(fresh, link.get_attribute('href'))
        expect(fresh.get_by_role('button', name='카메라 켜기', exact=True)).to_be_enabled(timeout=20000)
        fresh.clock.install()
        fresh.clock.fast_forward(601000)
        expect(fresh.locator('[data-role=status]')).to_contain_text('시간이 지났어요')
        expect(fresh.locator('[data-role=recovery]')).to_contain_text('새 QR')
        expect(fresh.get_by_role('button', name='카메라 켜기', exact=True)).to_be_disabled()
        pc.get_by_role('button', name='촬영 연결 취소', exact=True).click()
        browser.close()
    print('PASS: permission retry, offline photo retention, failed upload retry with stable request ID,')
    print('      PC display acknowledgment/image-load recovery, no duplicate registration,')
    print('      live cancellation/reissue, expiry recovery and a fresh QR.')


if __name__ == '__main__':
    main()
