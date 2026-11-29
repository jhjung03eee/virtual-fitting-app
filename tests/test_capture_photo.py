"""실제 검사 규칙에 가짜 포즈를 넣어 전송·재촬영·검사 실패를 GPU 없이 검증한다."""
import base64
import io
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app'))

from capture_photo import CapturePhotoError, decode_photo, inspect_capture  # noqa: E402
from capture_sessions import CaptureSessionError, CaptureSessions  # noqa: E402
from mobile_capture import MobileCapture  # noqa: E402
from photo_check import inspect_photo  # noqa: E402
from test_photo_guide import landmarks  # noqa: E402


def data_url(image=None, fmt='JPEG'):
    image = image if image is not None else Image.new('RGB', (900, 1200), (180, 180, 180))
    content = io.BytesIO()
    image.save(content, format=fmt, exif=image.getexif())
    return 'data:image/' + ('jpeg' if fmt == 'JPEG' else fmt.lower()) + ';base64,' + base64.b64encode(content.getvalue()).decode()


class TestCapturePhoto(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.sessions = CaptureSessions(clock=lambda: self.now)
        self.mobile = MobileCapture(lambda: 'https://demo.gradio.live', self.sessions)
        self.token = self.sessions.create('pc-a').token
        self.sessions.connect(self.token, 'phone-a')

    def submit(self, image=None):
        return self.mobile.submit(self.token, 'phone-a', data_url(image), 'request-a')

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_accepted_photo_caches_report_and_guide_for_correct_pc(self, pose):
        result = self.submit()
        self.assertEqual(result['outcome'], 'accepted')
        self.assertTrue(result['pose_checked'])
        self.assertTrue(result['guide'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(pose.call_count, 1)
        self.assertEqual(self.sessions.status(self.token, 'pc-a').state, 'ready')
        with self.assertRaises(CaptureSessionError):
            self.sessions.take_result(self.token, 'pc-b')
        delivery = self.sessions.take_result(self.token, 'pc-a')
        self.assertEqual(delivery.review['metrics'], result['metrics'])
        self.assertEqual(delivery.review['outcome'], 'accepted')
        self.assertTrue(delivery.guide)
        self.assertEqual(Image.open(io.BytesIO(delivery.photo)).size, (900, 1200))
        with self.assertRaises(CaptureSessionError):
            self.sessions.take_result(self.token, 'pc-a')

    @patch('photo_check.run_pose', return_value=(landmarks(nose_y=.4), None))
    def test_rejected_photo_does_not_occupy_slot_and_can_be_retaken(self, pose):
        result = self.submit()
        self.assertEqual(result['outcome'], 'rejected')
        self.assertIn('가까이', result['message'])
        self.assertEqual(self.sessions.status(self.token, 'pc-a').state, 'connected')
        self.assertIsNone(self.sessions.take_photo(self.token, 'pc-a'))
        pose.return_value = (landmarks(), None)
        self.assertEqual(self.submit()['outcome'], 'accepted')

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_pc_receives_photo_guide_and_review_without_second_inference(self, pose):
        result = self.submit()
        person, guide, review, delivery_id = self.mobile.receive('pc-a', self.token)
        self.assertEqual(person.size, (900, 1200))
        self.assertIsNotNone(guide)
        self.assertEqual(review['message'], result['message'])
        self.assertEqual(review['metrics'], result['metrics'])
        self.assertEqual(pose.call_count, 1)
        self.assertEqual(self.mobile.receive('pc-a', self.token)[3], delivery_id)
        self.sessions.acknowledge(self.token, 'pc-a', delivery_id)
        self.assertIsNone(self.mobile.receive('pc-a', self.token))
        self.assertEqual(self.sessions.mobile_status(self.token, 'phone-a').state, 'delivered')

    def test_pc_poll_waits_without_inspecting_or_clearing_connection(self):
        self.assertIsNone(self.mobile.receive('pc-a', None))
        self.assertIsNone(self.mobile.receive('pc-a', self.token))
        self.assertEqual(self.sessions.status(self.token, 'pc-a').state, 'connected')

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_another_pc_cannot_receive_ready_photo(self, pose):
        self.submit()
        with self.assertRaises(CaptureSessionError):
            self.mobile.receive('pc-b', self.token)
        self.assertIsNotNone(self.mobile.receive('pc-a', self.token))

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_reissue_cancel_and_expiry_prevent_receiving_stale_photo(self, pose):
        for action in ('reissue', 'cancel', 'expiry'):
            with self.subTest(action=action):
                self.setUp()
                self.submit()
                if action == 'reissue':
                    new_token, _ = self.mobile.issue('pc-a', self.token)
                elif action == 'cancel':
                    self.mobile.cancel('pc-a', self.token)
                else:
                    self.now = 600
                with self.assertRaises(CaptureSessionError):
                    self.mobile.receive('pc-a', self.token)
                if action == 'reissue':
                    self.assertIsNone(self.mobile.receive('pc-a', new_token))

    @patch('photo_check.run_pose', return_value=([], None))
    def test_no_person_is_rejected_without_retrying_pose(self, pose):
        result = self.submit()
        self.assertEqual(result['outcome'], 'rejected')
        self.assertIn('사람을 찾지 못', result['message'])
        self.assertEqual(pose.call_count, 1)
        self.assertIsNone(self.sessions.take_photo(self.token, 'pc-a'))

    @patch('photo_check.run_pose', side_effect=RuntimeError('internal model path'))
    def test_pose_failure_is_unavailable_and_is_not_a_pass(self, pose):
        result = self.submit()
        self.assertEqual(result['outcome'], 'unavailable')
        self.assertFalse(result['pose_checked'])
        self.assertNotIn('internal model path', str(result))
        self.assertEqual(pose.call_count, 1)
        self.assertIsNone(self.sessions.take_photo(self.token, 'pc-a'))

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_warning_only_still_accepted_and_warning_is_preserved(self, pose):
        result = self.submit(Image.new('RGB', (540, 720)))
        self.assertEqual(result['outcome'], 'accepted')
        self.assertTrue(result['warnings'])
        self.assertIn('해상도', result['message'])
        self.assertTrue(self.sessions.take_result(self.token, 'pc-a').review['warnings'])

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_duplicate_submission_does_not_reinspect_or_overwrite(self, pose):
        self.submit()
        result = self.mobile.submit(self.token, 'phone-a', 'invalid data', 'request-b')
        self.assertEqual(result['outcome'], 'accepted')
        self.assertEqual(result['request_id'], 'request-b')
        self.assertEqual(pose.call_count, 1)

    @patch('mobile_capture.inspect_capture')
    def test_expired_or_wrong_phone_is_rejected_before_decoding(self, inspect):
        result = self.mobile.submit(self.token, 'phone-b', '', 'request-a')
        self.assertEqual(result['outcome'], 'closed')
        inspect.assert_not_called()
        self.now = 600
        self.assertEqual(self.submit()['outcome'], 'closed')
        inspect.assert_not_called()

    def test_cancel_reissue_or_expiry_during_inspection_never_saves_stale_photo(self):
        for action in ('cancel', 'reissue', 'expiry'):
            with self.subTest(action=action):
                self.now = 0
                self.token = self.sessions.create('pc-a').token
                self.sessions.connect(self.token, 'phone-a')

                def slow_pose(image):
                    if action == 'cancel':
                        self.sessions.cancel(self.token, 'pc-a')
                    elif action == 'reissue':
                        self.new_token = self.sessions.create('pc-a').token
                    else:
                        self.now = 600
                    return landmarks(), None

                with patch('photo_check.run_pose', side_effect=slow_pose):
                    self.assertEqual(self.submit()['outcome'], 'closed')
                if action == 'reissue':
                    self.assertIsNone(self.sessions.take_photo(self.new_token, 'pc-a'))

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_exif_rotation_matches_pc_and_metadata_is_removed(self, pose):
        photo = Image.new('RGB', (1200, 900))
        photo.getexif()[274] = 6  # rotate 90 degrees, portrait after normalization
        photo.getexif()[270] = 'private metadata'
        pc = inspect_photo(photo)
        mobile = inspect_capture(data_url(photo))
        self.assertEqual(pc.image.size, (900, 1200))
        self.assertEqual(pc.check, mobile.check)
        result = self.submit(photo)
        self.assertEqual(result['outcome'], 'accepted')
        stored = Image.open(io.BytesIO(self.sessions.take_photo(self.token, 'pc-a')))
        self.assertEqual(stored.size, (900, 1200))
        self.assertEqual(dict(stored.getexif()), {})

    def test_invalid_file_input_is_recoverable(self):
        for data in (None, '', 'data:text/plain;base64,aGVsbG8=',
                     'data:image/jpeg;base64,not-base64!', 'data:image/jpeg;base64,aGVsbG8='):
            with self.subTest(data=data):
                result = self.mobile.submit(self.token, 'phone-a', data, 'request-a')
                self.assertEqual(result['outcome'], 'invalid')
                self.assertIsNone(self.sessions.take_photo(self.token, 'pc-a'))

    def test_file_and_pixel_limits_are_checked_before_inference(self):
        with patch('capture_photo.MAX_PHOTO_BYTES', 10), self.assertRaises(CapturePhotoError):
            decode_photo(data_url())
        with patch('capture_photo.MAX_PIXELS', 10), self.assertRaises(CapturePhotoError):
            decode_photo(data_url())

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_large_image_is_downscaled_without_upscaling_small_images(self, pose):
        result = inspect_capture(data_url(Image.new('RGB', (1800, 2400))))
        self.assertEqual(result.image.size, (1536, 2048))
        small = inspect_capture(data_url(Image.new('RGB', (300, 400))))
        self.assertEqual(small.image.size, (300, 400))

    def test_unsupported_internal_image_format_is_rejected(self):
        stream = io.BytesIO()
        Image.new('RGB', (4, 4)).save(stream, format='GIF')
        forged = 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode()
        with self.assertRaises(CapturePhotoError):
            decode_photo(forged)

    def test_cached_review_is_not_mutated_after_submission(self):
        review = {'warnings': ['original']}
        self.sessions.submit_photo(self.token, 'phone-a', b'photo', review, b'guide')
        review['warnings'].append('changed')
        result = self.sessions.take_result(self.token, 'pc-a')
        self.assertEqual(result.review['warnings'], ['original'])
        self.assertNotIn('photo', repr(result))

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_already_ready_page_can_explicitly_retake_within_same_qr(self, pose):
        self.submit()
        mode, config = self.mobile.enter({'mode': 'capture', 'token': self.token}, 'phone-a')
        self.assertTrue(mode)
        self.assertTrue(config['active'])
        self.assertIn('이미 사진', config['message'])

    def test_pc_and_mobile_rules_match_for_good_and_bad_pose(self):
        for lm in (landmarks(), landmarks(nose_y=.4), landmarks(wrist_dx=.5), []):
            image = Image.new('RGB', (900, 1200), (180, 180, 180))
            with patch('photo_check.run_pose', return_value=(lm, None)) as pose:
                pc = inspect_photo(image)
                mobile = inspect_capture(data_url(image))
                self.assertEqual(pc.check, mobile.check)
                self.assertEqual(pose.call_count, 2)

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_lost_phone_response_recovers_before_and_after_pc_ack(self, pose):
        self.submit()
        before = self.mobile.connection_status('phone-a', self.token, include_review=True)
        self.assertEqual(before['state'], 'ready')
        self.assertTrue(before['review']['pose_checked'])
        self.assertTrue(before['guide'])
        delivery_id = self.mobile.receive('pc-a', self.token)[3]
        self.sessions.acknowledge(self.token, 'pc-a', delivery_id)
        after = self.mobile.connection_status('phone-a', self.token, include_review=True)
        self.assertEqual(after['state'], 'delivered')
        self.assertIsNone(after['guide'])
        retry = self.submit()
        self.assertEqual(retry['outcome'], 'accepted')
        self.assertTrue(retry['delivered'])
        self.assertEqual(pose.call_count, 1)
        self.assertEqual(self.mobile.connection_status('phone-b', self.token)['state'], 'closed')

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_explicit_retake_after_pc_ack_replaces_photo_once_and_rejects_old_receipt(self, pose):
        first = self.submit()
        first_id = first['delivery_id']
        self.sessions.acknowledge(self.token, 'pc-a', first_id)
        self.assertEqual(self.sessions.owner_token('pc-a'), self.token)
        image = data_url(Image.new('RGB', (900, 1200), '#408060'))
        second = self.mobile.submit(self.token, 'phone-a', image, 'request-b', first_id)
        self.assertEqual(second['outcome'], 'accepted')
        self.assertNotEqual(second['delivery_id'], first_id)
        person, _, _, second_id = self.mobile.receive('pc-a', self.token)
        self.assertLess(abs(person.getpixel((10, 10))[1] - 128), 4)
        retry = self.mobile.submit(self.token, 'phone-a', image, 'request-b', first_id)
        self.assertTrue(retry['already_ready'])
        self.assertEqual(retry['delivery_id'], second_id)
        self.assertEqual(pose.call_count, 2)
        with self.assertRaises(CaptureSessionError):
            self.sessions.acknowledge(self.token, 'pc-a', first_id)
        # A delayed old replacement must not overwrite the newer photo.
        stale = self.mobile.submit(self.token, 'phone-a', image, 'request-c', first_id)
        self.assertEqual(stale['outcome'], 'closed')
        self.assertEqual(self.mobile.receive('pc-a', self.token)[3], second_id)
        self.assertEqual(pose.call_count, 2)

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_rejected_replacement_preserves_previous_pc_photo_and_can_retry(self, pose):
        first = self.submit()
        first_id = first['delivery_id']
        pose.return_value = ([], None)
        rejected = self.mobile.submit(self.token, 'phone-a', data_url(), 'request-b', first_id)
        self.assertEqual(rejected['outcome'], 'rejected')
        self.assertEqual(self.mobile.receive('pc-a', self.token)[3], first_id)
        pose.return_value = (landmarks(), None)
        accepted = self.mobile.submit(self.token, 'phone-a', data_url(), 'request-c', first_id)
        self.assertEqual(accepted['outcome'], 'accepted')
        self.assertNotEqual(accepted['delivery_id'], first_id)

    @patch('photo_check.run_pose', return_value=(landmarks(), None))
    def test_retake_does_not_extend_expiry_or_allow_a_different_phone(self, pose):
        first = self.submit()
        first_id = first['delivery_id']
        self.assertEqual(self.mobile.submit(self.token, 'phone-b', data_url(), 'request-b', first_id)['outcome'], 'closed')
        self.now = 599
        second = self.mobile.submit(self.token, 'phone-a', data_url(), 'request-b', first_id)
        self.assertEqual(second['expires_in'], 1)
        self.now = 600
        self.assertEqual(self.mobile.submit(self.token, 'phone-a', data_url(), 'request-c', second['delivery_id'])['outcome'], 'closed')

    def test_concurrent_retry_reports_processing_without_second_inference(self):
        started, finish = threading.Event(), threading.Event()

        def slow_pose(image):
            started.set()
            self.assertTrue(finish.wait(timeout=5))
            return landmarks(), None

        with patch('photo_check.run_pose', side_effect=slow_pose) as pose, ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.submit)
            self.assertTrue(started.wait(timeout=5))
            try:
                retry = self.submit()
                self.assertEqual(retry['outcome'], 'processing')
                self.assertEqual(self.mobile.connection_status('phone-a', self.token)['state'], 'checking')
                self.assertEqual(pose.call_count, 1)
            finally:
                finish.set()
            self.assertEqual(first.result(timeout=5)['outcome'], 'accepted')

    def test_concurrent_replacement_keeps_previous_photo_and_checks_new_photo_once(self):
        with patch('photo_check.run_pose', return_value=(landmarks(), None)):
            first_id = self.submit()['delivery_id']
        started, finish = threading.Event(), threading.Event()

        def slow_pose(image):
            started.set()
            self.assertTrue(finish.wait(timeout=5))
            return landmarks(), None

        image = data_url()
        with patch('photo_check.run_pose', side_effect=slow_pose) as pose, ThreadPoolExecutor(max_workers=1) as pool:
            replacement = pool.submit(self.mobile.submit, self.token, 'phone-a', image, 'request-b', first_id)
            self.assertTrue(started.wait(timeout=5))
            try:
                retry = self.mobile.submit(self.token, 'phone-a', image, 'request-b', first_id)
                self.assertEqual(retry['outcome'], 'processing')
                self.assertEqual(self.mobile.receive('pc-a', self.token)[3], first_id)
                # An old image can finish loading while the replacement is inspected.
                self.sessions.acknowledge(self.token, 'pc-a', first_id)
                self.assertEqual(pose.call_count, 1)
            finally:
                finish.set()
            result = replacement.result(timeout=5)
            self.assertEqual(result['outcome'], 'accepted')
            self.assertNotEqual(result['delivery_id'], first_id)
            self.assertEqual(self.sessions.status(self.token, 'pc-a').state, 'ready')

    @patch('photo_check.run_pose', side_effect=RuntimeError('temporary failure'))
    def test_temporary_check_failure_releases_slot_for_same_photo_retry(self, pose):
        self.assertEqual(self.submit()['outcome'], 'unavailable')
        self.assertEqual(self.mobile.connection_status('phone-a', self.token)['state'], 'connected')
        pose.side_effect = None
        pose.return_value = (landmarks(), None)
        self.assertEqual(self.submit()['outcome'], 'accepted')


if __name__ == '__main__':
    unittest.main()
