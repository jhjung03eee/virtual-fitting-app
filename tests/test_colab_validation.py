"""Upload bundle integrity/privacy and honest GPU validation status, without GPU."""
import hashlib
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_colab_validation import eligible, merge_file, notebook  # noqa: E402
from colab_validation import MANUAL_CHECKS, safe_relative, validation_status, verify_bundle  # noqa: E402


class TestValidationBundle(unittest.TestCase):
    def test_personal_data_credentials_and_runtime_files_are_never_eligible(self):
        for name in ('data/person/me.png', 'data/garment/tee.png', 'data/samples/product.jpg',
                     'data/size_charts/uploaded_123.json', 'data/fit_eval/people.csv',
                     '예외 데이터/raw.csv', '.git/config', '.env', 'ngrok.yml',
                     'app/assets/me.jpg', 'outputs/actual_result.png', '.scratch/weights.safetensors'):
            with self.subTest(name=name):
                self.assertFalse(eligible(name))
        self.assertTrue(eligible('data/size_charts/sample_tshirt.json'))
        self.assertTrue(eligible('app/assets/mobile_capture.js'))

    def test_upload_changed_or_missing_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'app').mkdir()
            source = root / 'app/main.py'
            source.write_bytes(b'original')
            manifest = {'schema': 1, 'files': {'app/main.py': hashlib.sha256(b'original').hexdigest()}}
            (root / 'validation_manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(verify_bundle(root), manifest)
            source.write_bytes(b'wrong revision')
            with self.assertRaises(ValueError):
                verify_bundle(root)
            source.unlink()
            with self.assertRaises(ValueError):
                verify_bundle(root)

    def test_manifest_cannot_point_outside_upload_folder(self):
        for name in ('../secret', '/etc/passwd', 'app/../secret', 'C:/secret',
                     'app\\secret', 'app//main.py', ''):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_relative(name)
        self.assertEqual(str(safe_relative('app/main.py')), 'app/main.py')

    def test_upstream_changes_are_kept_when_local_did_not_change_file(self):
        self.assertEqual(merge_file('app/x.py', b'base', b'base', b'new master'), b'new master')
        self.assertEqual(merge_file('app/x.py', b'base', b'local', b'base'), b'local')

    def test_conflicting_deletion_stops_packaging(self):
        with self.assertRaises(ValueError):
            merge_file('app/x.py', b'base', None, b'new master')

    def test_notebook_code_cells_compile_and_have_no_saved_outputs(self):
        document = notebook()
        for item in document['cells']:
            if item['cell_type'] == 'code':
                compile(''.join(item['source']), '<validation notebook>', 'exec')
                self.assertEqual(item['outputs'], [])
                self.assertIsNone(item['execution_count'])

    def run_upload_cell(self, raw, parent):
        source = ''.join(notebook()['cells'][2]['source'])
        source = source.replace("Path('/content/fitcheck-validation')", f'Path({str(parent)!r})')
        google = ModuleType('google')
        colab = ModuleType('google.colab')
        colab.files = SimpleNamespace(upload=lambda: {'FitCheck_GPU_validation.zip': raw})
        namespace = {'subprocess': subprocess, 'sys': sys}
        with patch.dict(sys.modules, {'google': google, 'google.colab': colab}), patch('subprocess.run'):
            exec(compile(source, '<Colab upload cell>', 'exec'), namespace)
        return namespace

    def test_actual_notebook_upload_cell_unpacks_and_checks_an_uploaded_zip(self):
        content = b'# uploaded source\n'
        manifest = {'schema': 1, 'master_commit': 'master-test',
                    'files': {'app/main.py': hashlib.sha256(content).hexdigest()}}
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr('fitcheck/validation_manifest.json', json.dumps(manifest))
            archive.writestr('fitcheck/app/main.py', content)
        with tempfile.TemporaryDirectory() as folder:
            state = self.run_upload_cell(raw.getvalue(), folder)
            self.assertEqual((state['APP'] / 'app/main.py').read_bytes(), content)

    def test_actual_upload_cell_rejects_traversal_before_writing_files(self):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, 'w') as archive:
            archive.writestr('fitcheck/../outside.txt', b'wrong')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                self.run_upload_cell(raw.getvalue(), folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_notebook_forwards_child_stderr_before_reporting_step_failure(self):
        source = next(''.join(item['source']) for item in notebook()['cells']
                      if item['cell_type'] == 'code' and 'def run_step(command)' in ''.join(item['source']))
        successful = SimpleNamespace(stdout=iter(['install finished\n']), wait=lambda: 0, poll=lambda: 0)
        failed = SimpleNamespace(stdout=iter(['RuntimeError: actual probe cause\n']), wait=lambda: 1, poll=lambda: 1)
        output = io.StringIO()
        namespace = {'subprocess': subprocess, 'sys': sys, 'TOOL': Path('validation.py')}
        with patch('subprocess.Popen', side_effect=[successful, failed]), redirect_stdout(output):
            exec(compile(source, '<Colab setup cell>', 'exec'), namespace)
            with self.assertRaises(RuntimeError):
                namespace['run_step']('probe')
        self.assertIn('RuntimeError: actual probe cause', output.getvalue())


class TestValidationStatus(unittest.TestCase):
    def setUp(self):
        self.manual = dict.fromkeys(MANUAL_CHECKS, True)
        self.evidence = {'environment': {'status': 'passed'},
                         'sharing': {'status': 'passed', 'mode': 'gradio', 'gradio_transport_verified': True},
                         'launch': {'status': 'ready_for_manual_test', 'mode': 'gradio', 'real_engine_loaded': True}}

    def test_setup_alone_and_incomplete_manual_checks_stay_pending(self):
        self.assertEqual(validation_status(self.evidence, {}), 'pending')
        self.manual['actual_tryon'] = False
        self.assertEqual(validation_status(self.evidence, self.manual), 'pending')

    def test_full_gradio_run_can_pass_only_with_matching_transport(self):
        self.assertEqual(validation_status(self.evidence, self.manual), 'passed_gradio')
        self.evidence['sharing']['mode'] = 'ngrok'
        self.assertEqual(validation_status(self.evidence, self.manual), 'pending')

    def test_ngrok_run_is_never_recorded_as_gradio_pass(self):
        for name in ('launch', 'sharing'):
            self.evidence[name]['mode'] = 'ngrok'
        self.evidence['sharing']['gradio_transport_verified'] = False
        self.assertEqual(validation_status(self.evidence, self.manual), 'passed_ngrok_only')

    def test_failed_latest_launch_cannot_reuse_a_previous_pass(self):
        self.evidence['launch']['status'] = 'starting'
        self.assertEqual(validation_status(self.evidence, self.manual), 'pending')


if __name__ == '__main__':
    unittest.main()
