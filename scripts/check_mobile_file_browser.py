"""Exercise mobile file selection on the capture fixture, without GPU or personal photos."""
import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import expect, sync_playwright

from check_mobile_capture_browser import FAKE_CAMERA, open_page, read_photo


def picture(name, color='#40cc60', size=(800, 1200), orientation=None):
    image = Image.new('RGB', size, color)
    # Marks close to both edges reveal center cropping or accidental mirroring.
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 20, 50, 60), fill='#ff2020')
    draw.rectangle((size[0] - 50, size[1] - 60, size[0] - 10, size[1] - 20), fill='#2020ff')
    extension = name.rsplit('.', 1)[1]
    fmt = {'jpg': 'JPEG', 'png': 'PNG', 'webp': 'WEBP'}[extension]
    settings = {}
    if orientation:
        exif = Image.Exif()
        exif[274] = orientation
        exif[315] = 'synthetic metadata to remove'
        settings['exif'] = exif
    data = io.BytesIO()
    image.save(data, format=fmt, **settings)
    return {'name': name, 'mimeType': 'image/' + fmt.lower(), 'buffer': data.getvalue()}


def assert_pc_color(pc, color):
    pc.wait_for_function("""expected => {
        const img = document.querySelector('#fc-person-photo img');
        if (!img?.complete || !img.naturalWidth) return false;
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
        const ctx = canvas.getContext('2d'); ctx.drawImage(img, 0, 0);
        const rgb = ctx.getImageData(0, 0, 1, 1).data;
        return expected.every((value, i) => Math.abs(value - rgb[i]) < 8);
    }""", arg=color, timeout=20000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7890')
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / 'outputs'
    output.mkdir(exist_ok=True)
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='chrome', headless=True)
        context = browser.new_context()
        context.add_init_script(FAKE_CAMERA)
        pc = context.new_page()
        open_page(pc, args.url)
        pc.get_by_role('button', name='휴대폰으로 촬영하기', exact=True).click()
        link = pc.locator('#fc-capture-connection a')
        expect(link).to_be_visible()
        phone = context.new_page()
        phone.set_viewport_size({'width': 390, 'height': 844})
        phone.on('pageerror', lambda error: errors.append(str(error)))
        pc.on('pageerror', lambda error: errors.append(str(error)))
        open_page(phone, link.get_attribute('href'))
        camera = phone.locator('#fc-mobile-camera')
        choose = camera.locator('[data-action=choose-file]')
        file_input = camera.locator('[data-role=file-input]')
        preview = camera.locator('[data-role=preview]')
        status = camera.locator('[data-role=status]')
        use = camera.locator('[data-action=use]')
        expect(choose).to_be_enabled(timeout=20000)

        # Real chooser entry, cancellation, and no camera permission requirement.
        with phone.expect_file_chooser() as picker:
            choose.click()
        picker.value.set_files([])
        expect(preview).to_be_hidden()
        file_input.set_input_files(picture('portrait.png'))
        expect(status).to_contain_text('사진 전체를 전송')
        expect(preview).to_be_visible()
        expect(use).to_be_enabled()
        assert phone.evaluate('window.cameraCalls.length') == 0
        photo = read_photo(phone)
        assert photo.size == (800, 1200), photo.size
        assert photo.getpixel((30, 40))[0] > 220
        assert photo.getpixel((770, 1160))[2] > 220
        assert preview.evaluate("img => getComputedStyle(img).objectFit") == 'contain'
        expect(pc.locator('#fc-person-photo img')).to_have_count(0)
        previous = preview.get_attribute('src')
        with phone.expect_file_chooser() as picker:
            choose.click()
        picker.value.set_files([])
        expect(preview).to_have_attribute('src', previous)

        # Bad inputs leave the prepared picture usable; selecting the same file
        # again must emit change (the input value is reset after selection).
        invalid = [
            ({'name': 'wrong.heic', 'mimeType': 'image/heic', 'buffer': b'not a photo'}, 'JPG'),
            ({'name': 'broken.png', 'mimeType': 'image/png', 'buffer': b'bad bytes'}, '읽지 못'),
            ({'name': 'large.jpg', 'mimeType': 'image/jpeg', 'buffer': b'x' * (20 * 1024 * 1024 + 1)}, '20MB'),
        ]
        for payload, expected in invalid:
            file_input.set_input_files(payload)
            expect(status).to_contain_text(expected)
            expect(preview).to_have_attribute('src', previous)
            expect(use).to_be_enabled()
        file_input.set_input_files(picture('portrait.png'))
        expect(status).to_contain_text('사진 전체를 전송')
        expect(preview).not_to_have_attribute('src', previous)

        # EXIF-rotated landscape pixels become an upright full portrait JPEG.
        file_input.set_input_files(picture('rotated.jpg', size=(1200, 800), orientation=6))
        expect(status).to_contain_text('사진 전체를 전송')
        photo = read_photo(phone)
        assert photo.size == (800, 1200), photo.size
        assert not photo.getexif()
        assert photo.getpixel((760, 30))[0] > 200, photo.getpixel((760, 30))

        # Landscape uploads stay landscape, so the normal portrait rule rejects
        # them instead of cropping them into an artificial pass.
        file_input.set_input_files(picture('landscape.png', size=(1200, 800)))
        expect(status).to_contain_text('사진 전체를 전송')
        assert read_photo(phone).size == (1200, 800)
        use.click()
        expect(camera.locator('[data-role=review-message]')).to_contain_text('세로', timeout=20000)
        expect(pc.locator('#fc-person-photo img')).to_have_count(0)

        # Initial accepted file and a second, different file through the same QR.
        file_input.set_input_files(picture('accepted.png'))
        expect(status).to_contain_text('사진 전체를 전송')
        use.click()
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=20000)
        assert_pc_color(pc, (64, 204, 96))
        expect(pc.locator('#fc-photo-guide img')).to_be_visible()
        original = pc.locator('#fc-person-photo img').get_attribute('src')
        phone.reload(wait_until='domcontentloaded')
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=20000)
        expect(choose).to_be_enabled()
        file_input.set_input_files(picture('replacement.webp', '#80ee90', (2400, 3600)))
        expect(status).to_contain_text('사진 전체를 전송')
        assert read_photo(phone).size == (1365, 2048)
        expect(pc.locator('#fc-person-photo img')).to_have_attribute('src', original)
        use.click()
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=20000)
        assert_pc_color(pc, (128, 238, 144))
        expect(pc.locator('#fc-person-photo img')).not_to_have_attribute('src', original)
        original = pc.locator('#fc-person-photo img').get_attribute('src')
        file_input.set_input_files(picture('no-person.png', '#204060'))
        expect(status).to_contain_text('사진 전체를 전송')
        use.click()
        expect(camera.locator('[data-role=review-message]')).to_contain_text('사람을 찾지 못', timeout=20000)
        expect(pc.locator('#fc-person-photo img')).to_have_attribute('src', original)
        assert_pc_color(pc, (128, 238, 144))

        # Camera permission denial still permits choosing a file and resubmitting.
        phone.evaluate("window.cameraError = 'NotAllowedError'")
        camera.locator('[data-action=retake]').click()
        expect(status).to_contain_text('허용되지')
        expect(choose).to_be_enabled()
        file_input.set_input_files(picture('after-denial.png'))
        expect(status).to_contain_text('사진 전체를 전송')
        use.click()
        expect(camera.locator('[data-role=expiry]')).to_have_text('PC 등록 완료', timeout=20000)
        assert_pc_color(pc, (64, 204, 96))
        phone.screenshot(path=str(output / 'mobile_file_upload.png'), full_page=True)
        pc.screenshot(path=str(output / 'mobile_file_received_pc.png'), full_page=True)

        # An expired QR blocks new file uploads as well as camera shots.
        phone.clock.install()
        phone.clock.fast_forward(610000)
        expect(status).to_contain_text('시간이 지났어요')
        expect(choose).to_be_disabled()
        expect(file_input).to_be_disabled()
        expect(use).to_be_disabled()
        assert not errors, errors
        browser.close()
    print('PASS: mobile PNG/JPEG/WebP, EXIF, no crop, camera denial, cancellation, invalid files, '
          'same-file reselect, PC registration/replacement/rejection, reload, expiry.')


if __name__ == '__main__':
    main()
