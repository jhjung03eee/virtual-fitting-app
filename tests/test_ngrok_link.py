"""ngrok 인증 정보 처리/QR 주소/터널 정리 검증. 실제 계정/공개 연결은 사용하지 않는다."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'app'))

from mobile_capture import MobileCapture, capture_base_url  # noqa: E402
from ngrok_link import NgrokLink, NgrokSetupError, config_has_token, parse_auth_token, prepare_ngrok  # noqa: E402


class TestNgrokLink(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config_path = Path(self.directory.name) / 'ngrok.yml'
        self.config = SimpleNamespace(auth_token=None)
        self.sdk = Mock()
        self.fake_package = SimpleNamespace(
            conf=SimpleNamespace(PyngrokConfig=Mock(return_value=self.config),
                                 get_config_path=lambda config: str(self.config_path)), ngrok=self.sdk)
        self.package_patch = patch.dict(sys.modules, {'pyngrok': self.fake_package})
        self.package_patch.start()
        self.addCleanup(self.package_patch.stop)
        self.env_patch = patch.dict(os.environ, {'NGROK_AUTHTOKEN': ''})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_no_auth_in_noninteractive_session_exits_without_starting_tunnel(self):
        with self.assertRaisesRegex(NgrokSetupError, '계정 인증'):
            prepare_ngrok(interactive=False)
        self.sdk.connect.assert_not_called()
        self.sdk.set_auth_token.assert_not_called()

    def test_hidden_prompt_saves_token_only_to_user_config(self):
        prompt = Mock(return_value='test-token')
        with patch('builtins.print') as output:
            self.assertIs(prepare_ngrok(prompt=prompt, interactive=True), self.config)
        self.sdk.set_auth_token.assert_called_once_with('test-token', pyngrok_config=self.config)
        self.assertNotIn('test-token', str(output.call_args_list))

    def test_saved_v2_or_v3_credentials_skip_prompt(self):
        for text in ('version: 2\nauthtoken: test-token\n',
                     'version: 3\nagent:\n  authtoken: test-token\n'):
            self.config_path.write_text(text, encoding='utf-8')
            prompt = Mock()
            self.assertIs(prepare_ngrok(prompt=prompt, interactive=True), self.config)
            prompt.assert_not_called()

    def test_environment_credentials_skip_prompt(self):
        self.config.auth_token = 'test-token'
        prompt = Mock()
        self.assertIs(prepare_ngrok(prompt=prompt, interactive=True), self.config)
        prompt.assert_not_called()

    def test_empty_input_is_rejected(self):
        with patch('builtins.print'), self.assertRaises(NgrokSetupError):
            prepare_ngrok(prompt=lambda text: ' ', interactive=True, clipboard_reader=lambda: '')
        self.sdk.set_auth_token.assert_not_called()

    def test_dashboard_command_or_quoted_token_is_accepted(self):
        for text in ('test-token', ' "test-token" ', 'ngrok config add-authtoken test-token',
                     'ngrok.exe config add-authtoken "test-token"'):
            with self.subTest(text=text):
                self.assertEqual(parse_auth_token(text), 'test-token')

    def test_command_with_extra_arguments_is_not_executed_or_accepted(self):
        for text in ('ngrok config add-authtoken token; calc', 'token\nsecond line',
                     'ngrok config add-authtoken token --config another.yml', 'token\x16'):
            with self.subTest(text=text), self.assertRaises(NgrokSetupError):
                parse_auth_token(text)

    def test_empty_enter_uses_clipboard_only_after_input(self):
        clipboard = Mock(return_value='ngrok config add-authtoken test-token')
        with patch('builtins.print') as output:
            prepare_ngrok(prompt=lambda text: '', interactive=True, clipboard_reader=clipboard)
        clipboard.assert_called_once()
        self.sdk.set_auth_token.assert_called_once_with('test-token', pyngrok_config=self.config)
        self.assertNotIn('test-token', str(output.call_args_list))

    def test_control_v_can_use_clipboard(self):
        with patch('builtins.print'):
            prepare_ngrok(prompt=lambda text: '\x16', interactive=True, clipboard_reader=lambda: 'test-token')
        self.sdk.set_auth_token.assert_called_once_with('test-token', pyngrok_config=self.config)

    def test_bad_input_can_be_corrected_without_restarting(self):
        prompt = Mock(side_effect=['not a token', 'ngrok config add-authtoken test-token'])
        with patch('builtins.print'):
            prepare_ngrok(prompt=prompt, interactive=True)
        self.assertEqual(prompt.call_count, 2)
        self.sdk.set_auth_token.assert_called_once_with('test-token', pyngrok_config=self.config)

    def test_token_is_not_exposed_in_save_error(self):
        self.sdk.set_auth_token.side_effect = RuntimeError('secret-token')
        with patch('builtins.print'), self.assertRaises(NgrokSetupError) as caught:
            prepare_ngrok(prompt=lambda text: 'secret-token', interactive=True)
        self.assertNotIn('secret-token', str(caught.exception))

    def test_start_uses_https_and_does_not_record_photo_traffic(self):
        self.sdk.connect.return_value.public_url = 'https://test.ngrok-free.app'
        link = NgrokLink(self.config)
        self.assertEqual(link.start(7876), 'https://test.ngrok-free.app')
        self.sdk.connect.assert_called_once_with(addr='http://127.0.0.1:7876', proto='http',
                                                 bind_tls=True, inspect=False, pyngrok_config=self.config)
        link.close()
        link.close()
        self.sdk.disconnect.assert_called_once_with('https://test.ngrok-free.app', pyngrok_config=self.config)
        self.sdk.kill.assert_not_called()

    def test_http_only_tunnel_is_closed_and_rejected(self):
        self.sdk.connect.return_value.public_url = 'http://test.ngrok-free.app'
        link = NgrokLink(self.config)
        with self.assertRaisesRegex(NgrokSetupError, 'HTTPS'):
            link.start(7876)
        self.sdk.disconnect.assert_called_once()
        self.assertIsNone(link.url)

    def test_connection_error_displays_code_without_secret(self):
        self.sdk.connect.side_effect = RuntimeError('Your token secret-token failed ERR_NGROK_4018')
        with self.assertRaises(NgrokSetupError) as caught:
            NgrokLink(self.config).start(7876)
        self.assertIn('ERR_NGROK_4018', str(caught.exception))
        self.assertNotIn('secret-token', str(caught.exception))

    def test_qr_uses_ngrok_url_while_local_gradio_url_is_preserved(self):
        demo = SimpleNamespace(capture_public_url='https://test.ngrok-free.app',
                               share_url=None, local_url='http://127.0.0.1:7876')
        controller = MobileCapture(lambda: capture_base_url(demo))
        _, panel = controller.issue('pc-a', None)
        self.assertIn('https://test.ngrok-free.app/?mode=capture', panel)
        self.assertEqual(demo.local_url, 'http://127.0.0.1:7876')
        demo.capture_public_url = None
        demo.share_url = 'https://test.gradio.live'
        self.assertEqual(capture_base_url(demo), demo.share_url)
        demo.share_url = None
        self.assertEqual(capture_base_url(demo), demo.local_url)

    def test_invalid_user_config_has_clear_error(self):
        self.config_path.write_text('agent: [invalid', encoding='utf-8')
        with self.assertRaises(NgrokSetupError):
            config_has_token(self.config_path)


if __name__ == '__main__':
    unittest.main()
