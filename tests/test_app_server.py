"""Default Gradio and opt-in ngrok lifecycle, without GPU or public connections."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
sys.path.insert(0, str(ROOT / 'scripts'))
from app_server import run_server


class TestAppServer(unittest.TestCase):
    def demo(self):
        demo = Mock()
        demo.queue.return_value = demo
        demo.launch.return_value = (None, 'http://127.0.0.1:7864/', 'https://test.gradio.live')
        return demo

    def test_default_uses_gradio_without_loading_ngrok_or_credentials(self):
        demo = self.demo()
        with patch('ngrok_link.prepare_ngrok') as credentials, redirect_stdout(io.StringIO()):
            run_server(demo)
        self.assertTrue(demo.launch.call_args.kwargs['share'])
        credentials.assert_not_called()
        demo.close.assert_called_once()

    def test_ngrok_uses_actual_port_and_public_qr_address_then_cleans_own_link(self):
        demo = self.demo()
        config = object()
        with patch('ngrok_link.prepare_ngrok', return_value=config) as credentials, \
                patch('ngrok_link.NgrokLink') as factory, redirect_stdout(io.StringIO()):
            link = factory.return_value
            link.start.return_value = 'https://test.ngrok-free.dev'
            demo.block_thread.side_effect = lambda: self.assertEqual(demo.capture_public_url, link.start.return_value)
            run_server(demo, mode='ngrok', port=7864)
        credentials.assert_called_once_with(interactive=False)
        factory.assert_called_once_with(config)
        self.assertFalse(demo.launch.call_args.kwargs['share'])
        self.assertEqual(demo.launch.call_args.kwargs['server_port'], 7864)
        link.start.assert_called_once_with(7864)
        link.close.assert_called_once()
        demo.close.assert_called_once()
        self.assertIsNone(demo.capture_public_url)

    def test_ngrok_failure_closes_gradio_and_does_not_leave_app_running(self):
        demo = self.demo()
        with patch('ngrok_link.prepare_ngrok'), patch('ngrok_link.NgrokLink') as factory:
            factory.return_value.start.side_effect = RuntimeError('test tunnel failure')
            with self.assertRaisesRegex(RuntimeError, 'tunnel failure'):
                run_server(demo, mode='ngrok')
        demo.block_thread.assert_not_called()
        factory.return_value.close.assert_called_once()
        demo.close.assert_called_once()

    def test_gradio6_retries_only_the_removed_show_api_argument(self):
        demo = self.demo()
        demo.launch.side_effect = [TypeError("unexpected keyword argument 'show_api'"),
                                   (None, 'http://127.0.0.1:7860', 'https://test.gradio.live')]
        with redirect_stdout(io.StringIO()):
            run_server(demo)
        self.assertEqual(demo.launch.call_count, 2)
        self.assertNotIn('show_api', demo.launch.call_args.kwargs)
        demo = self.demo()
        demo.launch.side_effect = TypeError('unrelated launch problem')
        with self.assertRaisesRegex(TypeError, 'unrelated'):
            run_server(demo)
        self.assertEqual(demo.launch.call_count, 1)
        demo.close.assert_called_once()

    def test_invalid_mode_fails_before_launch(self):
        demo = self.demo()
        with self.assertRaises(ValueError):
            run_server(demo, mode='invalid')
        demo.launch.assert_not_called()


class TestNotebookSharing(unittest.TestCase):
    def test_notebooks_clone_selected_pr_branch_instead_of_master(self):
        for filename in ('run_app.ipynb', 'run_app_kaggle.ipynb'):
            document = json.loads((ROOT / 'notebooks' / filename).read_text(encoding='utf-8'))
            source = ''.join(document['cells'][2]['source'])
            self.assertIn('APP_REF = "master"', source)
            source = source.replace('APP_REF = "master"', 'APP_REF = "feature/mobile-capture-sessions"')
            with patch('os.path.exists', return_value=False), patch('os.makedirs'), \
                    patch('subprocess.run') as commands, redirect_stdout(io.StringIO()):
                exec(compile(source, filename, 'exec'), {})
            args = commands.call_args_list[0].args[0]
            self.assertEqual(args[args.index('--branch') + 1], 'feature/mobile-capture-sessions')
            self.assertTrue(commands.call_args_list[0].kwargs['check'])

    def test_existing_notebook_checkout_fetches_selected_ref_without_resetting_local_edits(self):
        document = json.loads((ROOT / 'notebooks/run_app.ipynb').read_text(encoding='utf-8'))
        source = ''.join(document['cells'][2]['source'])
        with patch('os.path.exists', return_value=True), patch('os.makedirs'), \
                patch('subprocess.run') as commands, redirect_stdout(io.StringIO()):
            exec(compile(source, '<download cell>', 'exec'), {})
        self.assertEqual(commands.call_args_list[0].args[0][-4:], ['fetch', '-q', 'origin', 'master'])
        self.assertEqual(commands.call_args_list[1].args[0][-4:], ['checkout', '-q', '--detach', 'FETCH_HEAD'])
        self.assertTrue(all(call.kwargs['check'] for call in commands.call_args_list))

    def execute(self, filename, mode, interrupted=False):
        document = json.loads((ROOT / 'notebooks' / filename).read_text(encoding='utf-8'))
        source = ''.join(document['cells'][5]['source'])
        self.assertIn('SHARE_MODE = "gradio"', source)
        source = source.replace('SHARE_MODE = "gradio"', f'SHARE_MODE = {mode!r}')
        captured = {}
        child = Mock()
        child.stdout = ['test app log\n']
        child.wait.return_value = 0
        child.poll.return_value = 0
        if interrupted:
            class InterruptedOutput:
                def __iter__(self):
                    raise KeyboardInterrupt
            child.stdout = InterruptedOutput()
            child.poll.return_value = None
        def create_process(*args, **kwargs):
            captured.update(kwargs['env'])
            return child
        namespace = {'os': __import__('os'), 'APP': str(ROOT), 'FASHN': '/tmp/fashn', 'WEIGHTS': '/tmp/weights'}
        output = io.StringIO()
        with patch('subprocess.run') as install, patch('subprocess.Popen', side_effect=create_process), \
                patch('getpass.getpass', return_value='private-example-token') as prompt, \
                patch.dict('os.environ', {'NGROK_AUTHTOKEN': 'stale-example-token'}), redirect_stdout(output):
            exec(compile(source, filename, 'exec'), namespace)
        self.assertNotIn('NGROK_AUTHTOKEN', namespace['run_env'])
        self.assertNotIn('private-example-token', output.getvalue())
        self.assertNotIn('stale-example-token', output.getvalue())
        if mode == 'ngrok':
            self.assertEqual(captured['NGROK_AUTHTOKEN'], 'private-example-token')
            prompt.assert_called_once()
            install.assert_called_once()
        else:
            self.assertNotIn('NGROK_AUTHTOKEN', captured)
            prompt.assert_not_called()
            install.assert_not_called()
        if interrupted:
            child.send_signal.assert_called_once_with(signal.SIGINT)
        return captured

    def test_colab_both_modes_and_kaggle_device_are_preserved(self):
        for filename in ('run_app.ipynb', 'run_app_kaggle.ipynb'):
            for mode in ('gradio', 'ngrok'):
                with self.subTest(filename=filename, mode=mode):
                    env = self.execute(filename, mode)
                    self.assertEqual(env['FITCHECK_SHARE_MODE'], mode)
                    if 'kaggle' in filename:
                        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')

    def test_stopping_notebook_stops_app_and_clears_local_credentials(self):
        self.execute('run_app.ipynb', 'ngrok', interrupted=True)

    def test_no_credentials_or_outputs_are_saved_in_notebooks(self):
        for filename in ('run_app.ipynb', 'run_app_kaggle.ipynb'):
            document = json.loads((ROOT / 'notebooks' / filename).read_text(encoding='utf-8'))
            for cell in document['cells']:
                if cell['cell_type'] == 'code':
                    self.assertEqual(cell['outputs'], [])
                    self.assertIsNone(cell['execution_count'])


if __name__ == '__main__':
    unittest.main()
