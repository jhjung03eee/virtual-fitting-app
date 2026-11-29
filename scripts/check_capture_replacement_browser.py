"""GPU 없는 촬영 fixture에서 휴대폰 재촬영/PC 파일 교체를 검증한다.

먼저 check_mobile_capture_browser.py --serve-fixture --port 7875를 실행한다.
"""
import argparse
import io

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from check_mobile_capture_browser import FAKE_CAMERA, open_page


def assert_manual_photo(pc):
    # Checking only the status text would miss an old phone image overwriting
    # the user's new image while inspection of the manual file still succeeds.
    pc.wait_for_function("""() => {
        const image = document.querySelector('#fc-person-photo img');
        if (!image?.complete || !image.naturalWidth) return false;
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 20;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(image, 0, 0, 20, 20);
        const [r, g, b] = ctx.getImageData(1, 1, 1, 1).data;
        return Math.abs(r - 32) < 5 && Math.abs(g - 64) < 5 && Math.abs(b - 96) < 5;
    }""", timeout=20000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7875')
    parser.add_argument('--pc-only', action='store_true')
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        context = browser.new_context()
        context.add_init_script(FAKE_CAMERA)
        pc = context.new_page()
        errors = []
        pc.on('pageerror', lambda error: errors.append(str(error)))
        open_page(pc, args.url)
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        link = pc.locator('#fc-capture-connection a')
        expect(link).to_be_visible()
        phone = context.new_page()
        phone.set_viewport_size({'width': 390, 'height': 844})
        phone.on('pageerror', lambda error: errors.append(str(error)))
        open_page(phone, link.get_attribute('href'))
        camera = phone.locator('#fc-mobile-camera')
        phone.evaluate("window.cameraColor = '#40cc60'")
        phone.get_by_role('button', name='카메라 켜기', exact=True).click()
        camera.locator('[data-action=capture]').click()
        camera.locator('[data-action=use]').click()
        expect(pc.locator('#fc-capture-connection')).to_contain_text('PC에 반영', timeout=20000)
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=15000)
        original = pc.locator('#fc-person-photo img').get_attribute('src')

        if not args.pc_only:
            # A deliberate new shot must work through the same QR, including after a reload.
            phone.reload(wait_until='domcontentloaded')
            retake = camera.locator('[data-action=retake]')
            expect(retake).to_be_visible(timeout=20000)
            expect(retake).to_be_enabled()
            phone.evaluate("window.cameraColor = '#80ee90'")
            retake.click()
            expect(camera.locator('[data-action=capture]')).to_be_enabled(timeout=15000)
            camera.locator('[data-action=capture]').click()
            camera.locator('[data-action=use]').click()
            expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=20000)
            expect(pc.locator('#fc-person-photo img')).not_to_have_attribute('src', original)
            expect(pc.locator('#fc-photo-guide img')).to_be_visible()

        # Real remove + immediate file selection used to discard/erase this upload.
        pc.locator('#fc-person-photo').get_by_role('button', name='Remove Image', exact=True).click()
        picture = io.BytesIO()
        Image.new('RGB', (300, 400), '#204060').save(picture, format='PNG')
        pc.locator('#fc-person-photo input[type=file]').set_input_files(
            {'name': 'manual-replacement.png', 'mimeType': 'image/png', 'buffer': picture.getvalue()})
        expect(pc.locator('#fc-person-photo img')).to_be_visible(timeout=20000)
        expect(pc.locator('#fc-photo-status')).to_contain_text('사람을 찾지 못', timeout=20000)
        assert_manual_photo(pc)
        expect(pc.locator('#fc-photo-guide img')).to_have_count(0)
        expect(pc.get_by_role('button', name='사진 수신 다시 확인', exact=True)).to_have_count(0)
        # A later phone status/receipt cannot restore the superseded photo.
        expect(camera.locator('[data-role=status]')).to_contain_text('종료', timeout=15000)
        expect(pc.locator('#fc-person-photo img')).not_to_have_attribute('src', original)

        # A manual upload must also win while the phone result is awaiting receipt.
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        expect(link).to_be_visible()
        phone = context.new_page()
        open_page(phone, link.get_attribute('href'))
        camera = phone.locator('#fc-mobile-camera')
        phone.evaluate("window.cameraColor = '#40cc60'")
        phone.get_by_role('button', name='카메라 켜기', exact=True).click()
        camera.locator('[data-action=capture]').click()
        blocked = []

        def block_image(route):
            blocked.append(route.request.url)
            route.abort('failed')

        pc.route('**/gradio_api/file=*', block_image)
        camera.locator('[data-action=use]').click()
        expect(pc.locator('#fc-capture-connection')).to_contain_text('화면에 표시', timeout=20000)
        assert blocked
        pc.unroute('**/gradio_api/file=*', block_image)
        pc.locator('#fc-person-photo input[type=file]').set_input_files(
            {'name': 'pending-replacement.png', 'mimeType': 'image/png', 'buffer': picture.getvalue()})
        expect(pc.locator('#fc-photo-status')).to_contain_text('사람을 찾지 못', timeout=20000)
        assert_manual_photo(pc)
        expect(camera.locator('[data-role=status]')).to_contain_text('종료', timeout=15000)
        expect(pc.locator('#fc-person-photo img')).to_be_visible()
        expect(pc.locator('#fc-photo-guide img')).to_have_count(0)
        assert not errors, errors
        browser.close()
    print('PASS: same-QR retake after delivery/reload, PC remove-and-upload replacement, no retry block.')


if __name__ == '__main__':
    main()
