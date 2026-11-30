"""실행 중인 UI 미리보기에서 QR/촬영 동작을 검증한다 (GPU/실제 카메라 미사용).

    python scripts/ui_preview.py --port 7874
    python scripts/check_mobile_capture_browser.py --url http://127.0.0.1:7874

전송까지 확인 (터미널 두 개에서 실행):
    python scripts/check_mobile_capture_browser.py --serve-fixture --port 7875
    python scripts/check_mobile_capture_browser.py --url http://127.0.0.1:7875 --check-upload

테스트용 canvas 영상을 카메라 대신 사용한다. Playwright와 Chrome이 필요하다.
실제 안드로이드/iOS 카메라 권한 및 회전 동작은 별도의 기기 확인이 필요하다.
"""
import argparse
import base64
import io
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright, expect


FAKE_CAMERA = """
window.cameraCalls = [];
window.stoppedTracks = 0;
Object.defineProperty(navigator, 'mediaDevices', {value: {
  getUserMedia: async (constraints) => {
    if (window.cameraError) throw new DOMException('test', window.cameraError);
    window.cameraCalls.push(constraints.video.facingMode.ideal);
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    function paint() {
      const [width, height] = window.cameraSize || [720, 960];
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width; canvas.height = height;
      }
      ctx.fillStyle = window.cameraColor || '#204060'; ctx.fillRect(0, 0, width, height);
      const cropWidth = Math.min(width, height * 3 / 4), cropHeight = cropWidth * 4 / 3;
      // Magenta edges must disappear when the landscape/tall frame is center-cropped.
      ctx.fillStyle = '#ff00ff';
      if (width > cropWidth) ctx.fillRect(0, 0, 12, height);
      if (height > cropHeight) ctx.fillRect(0, 0, width, 12);
      // A square on the left detects stretched pixels and accidental selfie mirroring.
      ctx.fillStyle = '#ef2020';
      ctx.fillRect((width - cropWidth) / 2 + cropWidth * 20 / 720,
                   (height - cropHeight) / 2 + cropHeight * 400 / 960,
                   cropWidth / 12, cropWidth / 12);
    }
    paint();
    const stream = canvas.captureStream(10);
    const interval = setInterval(paint, 100);
    const track = stream.getVideoTracks()[0];
    const originalStop = track.stop.bind(track);
    track.stop = () => { window.stoppedTracks++; clearInterval(interval); originalStop(); };
    track.getSettings = () => ({facingMode: constraints.video.facingMode.ideal});
    return stream;
  }
}, configurable: true});
"""


def read_photo(page):
    encoded = page.evaluate("""async () => {
        const blob = await (await fetch(document.querySelector('[data-role=preview]').src)).blob();
        return await new Promise(resolve => {
            const reader = new FileReader(); reader.onload = () => resolve(reader.result.split(',')[1]);
            reader.readAsDataURL(blob);
        });
    }""")
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def open_page(page, url):
    page.goto(url, wait_until='domcontentloaded')
    # Free ngrok URLs show an interstitial once per browser context.
    visit = page.get_by_role('button', name='Visit Site', exact=True)
    entry = page.get_by_role('button', name='휴대폰으로 촬영하기', exact=True)
    start = page.get_by_role('button', name='카메라 켜기', exact=True)
    # The interstitial is hydrated after DOMContentLoaded, so do not check count early.
    expect(visit.or_(entry).or_(start).first).to_be_visible(timeout=30000)
    if visit.is_visible():
        visit.click()


def assert_portrait_photo(photo, source_size):
    width, height = source_size
    unit = int(min(height, width * 4 / 3, 2048) // 4)
    assert photo.size == (unit * 3, unit * 4), (source_size, photo.size)
    # The guide is absent, cropped edges are absent, and the marker is not mirrored.
    for x, y in ((58, 48), (360, 150), (680, 430), (2, 2)):
        point = (round(x * photo.width / 720), round(y * photo.height / 960))
        assert all(abs(a - b) < 5 for a, b in zip(photo.getpixel(point), (32, 64, 96))), point
    assert photo.getpixel((round(40 * photo.width / 720), round(430 * photo.height / 960)))[0] > 200
    # A square stays square: resizing the full landscape image would stretch it.
    red, green, _ = photo.split()
    mask = Image.eval(red, lambda v: 255 if v > 180 else 0)
    mask = ImageChops.multiply(mask, Image.eval(green, lambda v: 255 if v < 80 else 0))
    left, top, right, bottom = mask.getbbox()
    assert abs((right - left) - (bottom - top)) <= 3, mask.getbbox()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:7874')
    parser.add_argument('--chrome', default=r'C:\Program Files\Google\Chrome\Application\chrome.exe')
    parser.add_argument('--check-upload', action='store_true', help='--serve-fixture 서버에서 검사 거절/재촬영/전송 검증')
    parser.add_argument('--serve-fixture', action='store_true', help='실제 검사 규칙+가짜 포즈로 검증용 서버 실행')
    parser.add_argument('--port', type=int, default=7875)
    args = parser.parse_args()
    if args.serve_fixture:
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / 'app'))
        sys.path.insert(0, str(root / 'tests'))
        from test_photo_guide import landmarks
        from ui_preview import main as preview

        def fixture_pose(image):
            # Blue camera frame -> no person, green frame -> valid pose.
            return (landmarks() if image.getpixel((0, 0))[1] > 150 else []), None

        sys.argv = [sys.argv[0], '--port', str(args.port)]
        with patch('photo_check.run_pose', side_effect=fixture_pose):
            preview()
        return
    output = Path(__file__).resolve().parents[1] / 'outputs'
    output.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome, headless=True,
                                     args=['--autoplay-policy=no-user-gesture-required'])
        pc = browser.new_page(viewport={'width': 1280, 'height': 1000})
        errors = []
        pc.on('pageerror', lambda error: errors.append(str(error)))
        open_page(pc, args.url)
        expect(pc.get_by_role('button', name='사진 수신 다시 확인', exact=True)).to_have_count(0)
        spectator = browser.new_page()
        open_page(spectator, args.url)
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        link = pc.get_by_role('link', name='촬영 화면 열기', exact=True)
        expect(link).to_be_visible(timeout=20000)
        capture_url = link.get_attribute('href')

        context = browser.new_context(viewport={'width': 390, 'height': 844}, is_mobile=True,
                                       has_touch=True, device_scale_factor=1)
        context.add_init_script(FAKE_CAMERA)
        mobile = context.new_page()
        mobile.on('pageerror', lambda error: errors.append(str(error)))
        open_page(mobile, capture_url)
        start = mobile.get_by_role('button', name='카메라 켜기', exact=True)
        expect(start).to_be_enabled(timeout=20000)
        expect(mobile.get_by_role('tab', name='01 사진')).to_have_count(0)
        camera = mobile.locator('#fc-mobile-camera')
        front = camera.get_by_role('button', name='전면 카메라', exact=True)
        rear = camera.get_by_role('button', name='후면 카메라', exact=True)
        # Selection works before permission is requested, then switches a running stream.
        expect(rear).to_have_attribute('aria-pressed', 'true')
        front.click()
        expect(front).to_have_attribute('aria-pressed', 'true')
        assert mobile.evaluate('window.cameraCalls') == []
        rear.click()

        # Permission denial must leave a working retry button.
        mobile.evaluate("window.cameraError = 'NotAllowedError'")
        start.click()
        expect(camera.locator('[data-role=status]')).to_contain_text('카메라 권한')
        expect(start).to_be_enabled()
        mobile.evaluate('window.cameraError = null')
        start.click()
        capture = camera.locator('[data-action=capture]')
        expect(capture).to_be_enabled()
        assert mobile.evaluate('window.cameraCalls') == ['environment']
        mobile.screenshot(path=str(output / 'mobile_capture_live.png'), full_page=True)

        # Changing stream dimensions models phone rotation without restarting the camera.
        # Include landscape, extra-tall, and downscaled high-resolution sources.
        for size in ((1280, 720), (720, 1280), (2560, 3840), (720, 960)):
            mobile.evaluate('size => window.cameraSize = size', list(size))
            mobile.wait_for_function("""size => {
                const video = document.querySelector('[data-role=video]');
                return video.videoWidth === size[0] && video.videoHeight === size[1];
            }""", arg=list(size))
            box = camera.locator('[data-role=stage]').bounding_box()
            assert abs(box['width'] / box['height'] - 3 / 4) < .002, box
            assert camera.locator('video').evaluate('(v) => getComputedStyle(v).objectFit') == 'cover'
            if size == (1280, 720):
                mobile.screenshot(path=str(output / 'mobile_capture_landscape_source.png'), full_page=True)
                mobile.set_viewport_size({'width': 844, 'height': 390})
                box = camera.locator('[data-role=stage]').bounding_box()
                assert abs(box['width'] / box['height'] - 3 / 4) < .002, box
                mobile.set_viewport_size({'width': 390, 'height': 844})
            capture.click()
            expect(camera.locator('[data-role=preview]')).to_be_visible()
            assert_portrait_photo(read_photo(mobile), size)
            box = camera.locator('[data-role=stage]').bounding_box()
            assert abs(box['width'] / box['height'] - 3 / 4) < .002, box
            camera.locator('[data-action=retake]').click()
            expect(capture).to_be_enabled()
        calls_before_flip = len(mobile.evaluate('window.cameraCalls'))
        for option, mirrored in ((front, 'true'), (rear, 'false'), (front, 'true')):
            option.click()
            expect(capture).to_be_enabled()
            expect(option).to_have_attribute('aria-pressed', 'true')
            expect(camera.locator('video')).to_have_attribute('data-mirrored', mirrored)
        assert mobile.evaluate('window.cameraCalls') == ['environment'] * calls_before_flip + ['user', 'environment', 'user']
        assert mobile.evaluate('window.stoppedTracks') == calls_before_flip + 2

        # A 10-second countdown can be cancelled; no photo is produced.
        camera.locator('[data-role=delay]').select_option('10')
        capture.click()
        expect(camera.locator('[data-role=countdown]')).to_have_text('10')
        expect(front).to_be_disabled()
        expect(rear).to_be_disabled()
        camera.locator('[data-action=cancel-timer]').click()
        expect(camera.locator('[data-role=countdown]')).to_be_hidden()
        expect(camera.locator('[data-role=preview]')).to_be_hidden()
        expect(capture).to_be_enabled()

        # Exercise both timed capture values without real waiting.
        mobile.clock.install()
        for delay in ('5', '10'):
            camera.locator('[data-role=delay]').select_option(delay)
            capture.click()
            mobile.clock.fast_forward(int(delay) * 1000 + 200)
            expect(camera.locator('[data-role=preview]')).to_be_visible()
            expect(camera.locator('[data-role=guide]')).to_be_hidden()
            camera.locator('[data-action=retake]').click()
            expect(capture).to_be_enabled()

        camera.locator('[data-role=delay]').select_option('0')
        capture.click()
        expect(camera.locator('[data-role=preview]')).to_be_visible()
        assert_portrait_photo(read_photo(mobile), (720, 960))
        with mobile.expect_download() as download:
            camera.locator('[data-role=download]').click()
        assert download.value.suggested_filename == 'fitcheck-photo.jpg'
        mobile.screenshot(path=str(output / 'mobile_capture_preview.png'), full_page=True)
        assert mobile.evaluate('window.stoppedTracks === window.cameraCalls.length')

        # Another mobile browser cannot claim the same QR.
        other = browser.new_page()
        open_page(other, capture_url)
        expect(other.locator('#fc-mobile-camera [data-role=status]')).to_contain_text('다른 휴대폰', timeout=20000)
        expect(other.get_by_role('button', name='카메라 켜기', exact=True)).to_be_disabled()
        other.close()

        if args.check_upload:
            use = camera.locator('[data-action=use]')
            use.click()
            expect(camera.locator('[data-role=review-message]')).to_contain_text('사람을 찾지 못', timeout=20000)
            expect(camera.locator('[data-role=preview]')).to_be_visible()
            expect(camera.locator('[data-action=retake]')).to_be_enabled()
            expect(use).to_be_enabled()
            expect(pc.locator('#fc-person-photo img')).to_have_count(0)
            expect(pc.locator('#fc-photo-guide img')).to_have_count(0)
            mobile.evaluate("window.cameraColor = '#20c060'")
            camera.locator('[data-action=retake]').click()
            expect(capture).to_be_enabled()
            capture.click()
            expect(camera.locator('[data-role=preview]')).to_be_visible()
            use.click()
            expect(camera.locator('[data-role=status]')).to_contain_text('검사가 완료', timeout=20000)
            expect(use).to_have_text('전송 완료')
            expect(use).to_be_disabled()
            expect(camera.locator('[data-role=review-guide]')).to_be_visible()
            expect(camera.locator('[data-action=retake]')).to_be_enabled()
            mobile.screenshot(path=str(output / 'mobile_capture_checked.png'), full_page=True)
            # The connected PC updates both existing image components automatically.
            expect(pc.locator('#fc-capture-connection')).to_contain_text('PC에 반영', timeout=20000)
            expect(pc.locator('#fc-person-photo img')).to_be_visible()
            expect(pc.locator('#fc-photo-guide img')).to_be_visible()
            expect(pc.locator('#fc-photo-status')).to_contain_text('사진이 가이드에 맞아요')
            expect(link).to_have_count(0)
            expect(spectator.locator('#fc-person-photo img')).to_have_count(0)
            expect(spectator.locator('#fc-photo-guide img')).to_have_count(0)
            pc.screenshot(path=str(output / 'mobile_capture_received_pc.png'), full_page=True)

            # A new local upload wins and cancels any outstanding QR.
            pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
            expect(link).to_be_visible(timeout=20000)
            old_capture_url = link.get_attribute('href')
            manual = io.BytesIO()
            Image.new('RGB', (720, 960), (32, 64, 96)).save(manual, format='PNG')
            pc.locator('#fc-person-photo input[type=file]').set_input_files(
                {'name': 'manual-test.png', 'mimeType': 'image/png', 'buffer': manual.getvalue()})
            expect(link).to_have_count(0, timeout=20000)
            expect(pc.locator('#fc-photo-status')).to_contain_text('사람을 찾지 못', timeout=20000)
            expect(pc.locator('#fc-photo-guide img')).to_have_count(0)
            cancelled = browser.new_page()
            open_page(cancelled, old_capture_url)
            expect(cancelled.locator('#fc-mobile-camera [data-role=status]')).to_contain_text('종료', timeout=20000)
            cancelled.close()
            pc.locator('#fc-person-photo').get_by_role('button', name='Remove Image', exact=True).click()
            expect(pc.locator('#fc-person-photo img')).to_have_count(0)
            expect(pc.locator('#fc-photo-guide img')).to_have_count(0)
            expect(pc.locator('#fc-photo-status')).to_contain_text('올리는 순간', timeout=20000)
        else:
            # Expiry disables retaking but lets the user save an already captured local photo.
            mobile.clock.fast_forward(600000)
            expect(camera.locator('[data-role=status]')).to_contain_text('시간이 지났어요')
            expect(camera.locator('[data-action=retake]')).to_be_disabled()

        pc.get_by_role('button', name='촬영 연결 취소', exact=True).click()
        expect(link).to_have_count(0)
        assert not errors, errors
        browser.close()
    print('PASS: QR, camera mode, permission retry, camera switch, 0/5/10s capture, cancellation,')
    print('      retake, clean/unmirrored JPEG, download, camera stop, isolated sessions.')
    print('PASS: landscape/tall/high-resolution streams, rotation, 3:4 viewport and JPEG,')
    print('      center crop, square marker proportions, 2048px limit, no guide in saved photo.')
    if args.check_upload:
        print('PASS: image event reaches Python, rejection preserves preview, retake passes,')
        print('      PC photo/review update, session isolation, manual upload cancels QR.')
    else:
        print('PASS: expired sessions disable retaking and retain the photo download.')
    print(f'Screenshots: {output}')


if __name__ == '__main__':
    main()
