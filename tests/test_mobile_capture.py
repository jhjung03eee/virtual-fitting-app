"""모바일 촬영 진입/QR 발급 테스트. 카메라 동작은 browser_mobile_capture.py에서 검증한다."""
import os
import sys
import unittest
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app'))

from capture_sessions import CaptureSessionError, CaptureSessions  # noqa: E402
from mobile_capture import MobileCapture, capture_url, qr_panel  # noqa: E402


class TestMobileCapture(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.sessions = CaptureSessions(clock=lambda: self.now)
        self.mobile = MobileCapture(lambda: 'https://demo.gradio.live/', self.sessions)

    def test_capture_url_keeps_mount_path_and_overwrites_old_parameters(self):
        result = capture_url('https://demo.example/app/?theme=dark&mode=old&token=old#old', 'new+token')
        parts = urlsplit(result)
        self.assertEqual(parts.path, '/app/')
        self.assertEqual(parts.fragment, '')
        self.assertEqual(parse_qs(parts.query), {'theme': ['dark'], 'mode': ['capture'], 'token': ['new+token']})

    def test_phone_requires_https_but_local_preview_can_use_http(self):
        for bad in ('', '/relative', 'javascript:alert(1)', 'http://192.168.0.1:7860',
                    'https://user:pass@example.com'):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                capture_url(bad, 'test')
        self.assertTrue(capture_url('http://127.0.0.1:7874', 'test').startswith('http://127.0.0.1:7874/'))

    def test_issue_qr_and_enter_once_for_each_phone(self):
        a, panel = self.mobile.issue('pc-a', None)
        b, _ = self.mobile.issue('pc-b', None)
        self.assertIn('data:image/svg+xml;base64,', panel)
        self.assertIn('noopener noreferrer', panel)
        mode, config = self.mobile.enter({'mode': 'capture', 'token': a}, 'phone-a')
        self.assertTrue(mode)
        self.assertTrue(config['active'])
        self.assertEqual(config['expires_in'], 600)
        self.assertTrue(self.mobile.enter({'mode': 'capture', 'token': b}, 'phone-b')[1]['active'])
        self.assertFalse(self.mobile.enter({'mode': 'capture', 'token': a}, 'phone-b')[1]['active'])
        self.assertNotIn('token', config)

    def test_normal_page_does_not_connect_a_phone(self):
        self.assertEqual(self.mobile.enter({}, 'pc-a'), (False, {'active': False}))

    def test_invalid_or_expired_qr_disables_camera(self):
        for query in ({'mode': 'capture'}, {'mode': 'capture', 'token': 'missing'}):
            self.assertEqual(self.mobile.enter(query, 'phone-a')[1]['active'], False)
        token, _ = self.mobile.issue('pc-a', None)
        self.now += 600
        mobile, config = self.mobile.enter({'mode': 'capture', 'token': token}, 'phone-a')
        self.assertTrue(mobile)
        self.assertFalse(config['active'])
        self.assertIn('만료', config['message'])

    def test_reissue_disables_old_qr_and_cancel_disables_new_qr(self):
        old, _ = self.mobile.issue('pc-a', None)
        new, _ = self.mobile.issue('pc-a', old)
        self.assertFalse(self.mobile.enter({'mode': 'capture', 'token': old}, 'phone-a')[1]['active'])
        self.assertEqual(self.mobile.cancel('pc-a', new), (None, ''))
        self.assertFalse(self.mobile.enter({'mode': 'capture', 'token': new}, 'phone-a')[1]['active'])

    def test_bad_public_url_does_not_invalidate_existing_connection(self):
        token, _ = self.mobile.issue('pc-a', None)
        self.mobile.base_url = lambda: 'http://192.168.0.1/'
        with self.assertRaises(ValueError):
            self.mobile.issue('pc-a', token)
        self.assertEqual(self.sessions.status(token, 'pc-a').state, 'waiting')

    def test_qr_link_is_escaped_and_local_address_is_explained(self):
        panel = qr_panel(capture_url('http://localhost:7874', 'token'), 600)
        self.assertIn('이 PC에서만', panel)
        self.assertIn('mode=capture&amp;token=token', panel)

    def test_cancel_does_not_accept_other_pc(self):
        token, _ = self.mobile.issue('pc-a', None)
        with self.assertRaises(CaptureSessionError):
            self.mobile.cancel('pc-b', token)
        self.assertEqual(self.sessions.status(token, 'pc-a').state, 'waiting')

    def test_restored_client_uses_server_signed_identity(self):
        ticket = self.mobile.client_ticket('pc-a')
        self.assertEqual(self.mobile.restore_client(ticket), 'pc-a')
        with self.assertRaises(ValueError):
            self.mobile.restore_client(ticket[:-1] + ('0' if ticket[-1] != '0' else '1'))
        with self.assertRaises(ValueError):
            self.mobile.restore_client('pc-a')
        other_server = MobileCapture(lambda: 'https://demo.gradio.live')
        with self.assertRaises(ValueError):
            other_server.restore_client(ticket)

    def test_client_ticket_expiry_and_invalid_encoding(self):
        from unittest.mock import patch
        with patch('mobile_capture.time.time', return_value=100):
            ticket = self.mobile.client_ticket('phone-a')
        with patch('mobile_capture.time.time', return_value=3701), self.assertRaises(ValueError):
            self.mobile.restore_client(ticket)
        for value in (None, {}, 'a' * 300, 'bad.bad', 'wrong.가나다'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.mobile.restore_client(value)


if __name__ == '__main__':
    unittest.main()
