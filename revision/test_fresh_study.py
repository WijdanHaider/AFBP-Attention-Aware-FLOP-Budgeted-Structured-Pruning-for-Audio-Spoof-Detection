"""Lightweight orchestration/provenance tests. No training or full evaluation."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run
import evaluate
from fresh_calibration import fresh_manifest, compare_records, sample_fresh


class FreshStudyTests(unittest.TestCase):
    def test_exact_three_independent_runs(self):
        runs = fresh_manifest()
        self.assertEqual([r['calibration_size'] for r in runs], [640, 160, 1280])
        for r in runs:
            self.assertEqual((r['seed'], r['epochs'], r['batch_size']), (123, 25, 32))
            self.assertEqual((r['gradient_weight'], r['variance_weight']), (.6, .4))
            self.assertEqual((r['retention_fraction'], r['minimum_channels']), (.25, 8))
            self.assertEqual(r['dense_source'], 'existing_dense_seed123')
            self.assertEqual(r['target_reduction'], .3788588162772679)
            self.assertEqual(r['tolerance'], .005)
            self.assertEqual(r['calibration_composition'], 'natural')

    def test_historical_claims_fail_closed(self):
        records = [dict(utterance_id=str(i), starts=[i], label=i % 2) for i in range(1280)]
        self.assertIn('unverified', compare_records(records, [])['status'])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'old.json'
            path.write_text(json.dumps({'utterances': records[:640]}))
            result = compare_records(records, [path])
            self.assertEqual(result['status'], 'recorded_inputs_match')
            self.assertFalse(result['historical_provenance_verified'])
            records[0]['starts'] = [900]
            self.assertIn('unverified', compare_records(records, [path])['status'])

    def test_expected_missing_runs_are_reported(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = {'paths': {'output_root': root}, 'evaluation': {'revision_roots': [root]}}
            self.assertEqual(len(evaluate.discover(cfg, 'fresh', [])), 3)
            entries = evaluate.discover(cfg, 'all', ['absent_reference'])
            self.assertEqual(len(entries), 28)
            self.assertTrue(all('discovery_error' in e for e in entries))

    def test_source_compiles_and_eval_has_no_training_calls(self):
        root = Path(__file__).parent
        for path in root.glob('*.py'):
            compile(path.read_text(encoding='utf-8'), str(path), 'exec')
        tree = ast.parse((root / 'evaluate.py').read_text())
        forbidden = {'train', 'sample_calibration', 'sample_fresh', 'run_one', '_execute', 'backward'}
        calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertFalse(calls & forbidden)

    def test_missing_checkpoint_never_loads_development_results(self):
        with self.assertRaisesRegex(FileNotFoundError, 'missing selected model'):
            evaluate.load_model({'discovery_error': 'missing selected model'})

    def test_export_excludes_models(self):
        import zipfile
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / 'reports'
            output.mkdir()
            (output / 'results.json').write_text('[]')
            child = output / 'run'
            child.mkdir()
            (child / 'scores.csv').write_text('utterance_id,spoof_label,spoof_score\n')
            (child / 'selected.pth').write_bytes(b'must not export')
            archive = Path(root) / 'export.zip'
            evaluate.main(['export', '--output', str(output), '--archive', str(archive)])
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()), {'results.json', 'run/scores.csv'})

    def test_nested_stream_and_tensor_hashes(self):
        # Tensor-free stand-in checks prefix persistence and hashing logic;
        # target --torch tests separately exercise the real crop sampler.
        class Tensor:
            def __init__(self, value): self.value = value
            def contiguous(self): return self
            def numpy(self): return self
            def tobytes(self): return str(self.value).encode()
        records = [dict(utterance_id=str(i), label=i % 2, starts=[i], segment_frames=64) for i in range(1280)]
        batches = [(Tensor(i),) for i in range(40)]
        original = dict(utterances=records, segment_sampling='stratified_random_bins')
        with tempfile.TemporaryDirectory() as root, patch.object(run, 'sample_calibration', return_value=(batches, original)):
            cfg = {'paths': {'output_root': root}}
            results = [sample_fresh(None, r, cfg) for r in fresh_manifest()]
            self.assertEqual([len(b) for b, m in results], [20, 5, 40])
            self.assertEqual(results[1][1]['utterances'], results[0][1]['utterances'][:160])
            self.assertEqual(results[0][1]['utterances'], results[2][1]['utterances'][:640])
            self.assertEqual(len({m['stream_records_sha256'] for b, m in results}), 1)
            self.assertEqual(len({m['tensors_sha256'] for b, m in results}), 3)
            # The CLI/spawn runner is a distinct initialized module. Calibration
            # must use that caller rather than importing an uninitialized run.
            from types import SimpleNamespace
            caller = SimpleNamespace(sample_calibration=lambda *a: (batches, original),
                                     write_json=run.write_json)
            with patch.object(run, 'sample_calibration', side_effect=AssertionError('wrong runner module')):
                for name in ('__main__', '__mp_main__'):
                    caller.__name__ = name
                    selected, meta = sample_fresh(None, fresh_manifest()[0], cfg, runner_module=caller)
                    self.assertEqual(len(selected), 20)
                    self.assertEqual(meta['records_sha256'], results[0][1]['records_sha256'])


if __name__ == '__main__':
    unittest.main()
