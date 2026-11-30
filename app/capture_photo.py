"""촬영 JPEG/PNG의 디코딩·공통 사진 검사·표시용 결과. 파일을 디스크에 쓰지 않는다."""
import base64
import binascii
import io

from PIL import Image, UnidentifiedImageError

from photo_check import inspect_photo


MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_SIDE = 2048


class CapturePhotoError(ValueError):
    pass


def decode_photo(data_url):
    """클라이언트의 MIME 표시를 신뢰하지 않고 이미지 형식/크기를 실제로 확인한다."""
    if not isinstance(data_url, str) or len(data_url) > (MAX_PHOTO_BYTES + 2) // 3 * 4 + 64:
        raise CapturePhotoError('사진 용량이 너무 크거나 데이터가 없어요. 다시 촬영해 주세요.')
    header, separator, encoded = data_url.partition(',')
    if not separator or header not in ('data:image/jpeg;base64', 'data:image/png;base64'):
        raise CapturePhotoError('JPEG 또는 PNG 사진을 보내 주세요.')
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise CapturePhotoError('사진 데이터가 올바르지 않아요. 다시 전송해 주세요.') from error
    if not content or len(content) > MAX_PHOTO_BYTES:
        raise CapturePhotoError('사진 용량이 너무 크거나 데이터가 없어요. 다시 촬영해 주세요.')
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in ('JPEG', 'PNG') or getattr(image, 'n_frames', 1) != 1:
                raise CapturePhotoError('JPEG 또는 PNG 사진 한 장을 보내 주세요.')
            if image.width * image.height > MAX_PIXELS:
                raise CapturePhotoError('사진 해상도가 너무 커요. 크기를 줄여 다시 보내 주세요.')
            image.load()
            return image.copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise CapturePhotoError('사진을 읽지 못했어요. 다시 촬영하거나 전송해 주세요.') from error


def jpeg_bytes(image):
    output = io.BytesIO()
    # EXIF/GPS 등 원본 메타데이터는 전송하지 않는다.
    image.convert('RGB').save(output, format='JPEG', quality=92, exif=b'')
    return output.getvalue()


def inspect_capture(data_url):
    image = decode_photo(data_url)
    # EXIF 방향은 inspect_photo에서 보정한다. 회전과 무관하게 긴 변만 제한한다.
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return inspect_photo(image)


def review_result(inspection):
    check = inspection.check
    if not inspection.pose_checked:
        outcome = 'unavailable'
    else:
        outcome = 'accepted' if check.ok else 'rejected'
    return {
        'outcome': outcome,
        'message': check.message(),
        'errors': list(check.errors),
        'warnings': list(check.warnings),
        'metrics': dict(check.metrics),
        'pose_checked': inspection.pose_checked,
    }
