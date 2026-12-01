"""Lightweight tests; --torch enables CPU tensor/resumption checks."""
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
import unittest

import run as runner
from manifest import manifest, digest

HERE = Path(__file__).resolve().parent
TENSOR_TESTS = '--torch' in sys.argv
if TENSOR_TESTS:
    sys.argv.remove('--torch')


def spawn_test_job(run):
    return run['id']


class ManifestTests(unittest.TestCase):
    def test_volatile_gpu_status_excluded_from_identity(self):
        self.assertEqual(runner.stable_environment({'gpu':'5090','nvidia_smi':'timestamp1'}),
                         runner.stable_environment({'gpu':'5090','nvidia_smi':'timestamp2'}))

    def test_exact_manifest_and_dependencies(self):
        runs = manifest()
        self.assertEqual(len(runs), 26)
        self.assertEqual(Counter(r['kind'] for r in runs), dict(dense=2, continuation=3, prune=21))
        self.assertEqual(Counter(r['group'] for r in runs), dict(continuation=3,
            additional_dense=2, additional_final=2, additional_global=2,
            uniform_moments=3, weights=3, floor=2, budget=6,
            calibration_size=2, calibration_composition=1))
        self.assertEqual(len({r['id'] for r in runs}), 26)
        for seed in (777, 2025):
            positions = {r['group']: i for i, r in enumerate(runs) if r['seed'] == seed}
            self.assertLess(positions['additional_dense'], positions['additional_final'])
            self.assertLess(positions['additional_dense'], positions['additional_global'])

    def test_one_factor_sensitivity(self):
        allowed = dict(weights={'gradient_weight', 'variance_weight'}, floor={'retention_fraction'},
                       budget={'target_reduction'}, calibration_size={'calibration_size'},
                       calibration_composition={'calibration_composition'}, uniform_moments={'moment_weights'})
        reference = next(r for r in manifest() if r['group'] == 'additional_final')
        metadata = {'id', 'seed', 'group', 'dense_source', 'exploratory'}
        for run in manifest():
            if run['group'] in allowed:
                changed = {k for k in run if run[k] != reference[k]} - metadata
                self.assertEqual(changed, allowed[run['group']])
                self.assertEqual(run['batch_size'], 32)
                self.assertEqual(run['epochs'], 25)

    def test_no_eval_or_hardware_suite_calls(self):
        tree = ast.parse((HERE/'run.py').read_text())
        calls = {node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertTrue(calls.isdisjoint({'predict_full', 'benchmark_model', 'compute_classification_metrics'}))
        self.assertNotIn("('eval',", (HERE/'run.py').read_text())

    def test_all_python_parses(self):
        for path in runner.source_files():
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))

    def test_in_tree_venv_excluded_from_code_identity(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'authoritative').mkdir()
            (root/'.venv'/'Lib'/'site-packages').mkdir(parents=True)
            (root/'run.py').write_text('pass')
            (root/'authoritative'/'models.py').write_text('pass')
            (root/'.venv'/'Lib'/'site-packages'/'external.py').write_text('not experiment source')
            with patch.object(runner,'HERE',root):
                self.assertEqual({str(p.relative_to(root)) for p in runner.source_files()},
                                 {str(Path('authoritative')/'models.py'),'run.py'})

    def test_hash_stable_sensitive(self):
        self.assertEqual(digest({'a':1,'b':2}), digest({'b':2,'a':1}))
        self.assertNotEqual(digest({'a':1}), digest({'a':2}))


class SchedulingTests(unittest.TestCase):
    def test_spawn_process_scheduler(self):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        from scheduling import schedule
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
            failures = schedule(manifest()[:3], lambda r:pool.submit(spawn_test_job,r),2,report=lambda _:None)
        self.assertEqual(failures,[])

    def test_parallel_dependencies_and_concurrency_limit(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from scheduling import schedule
        selected = manifest()[3:9]
        lock = threading.Lock()
        active, maximum, finished, observed = 0, 0, set(), []

        def execute(run):
            nonlocal active, maximum
            with lock:
                if run['kind'] == 'prune':
                    self.assertIn(run['seed'], finished)
                active += 1
                maximum = max(maximum, active)
            time.sleep(.02)
            with lock:
                active -= 1
                if run['kind'] == 'dense':
                    finished.add(run['seed'])
                observed.append(run['id'])
        with ThreadPoolExecutor(max_workers=4) as pool:
            failures = schedule(selected, lambda r: pool.submit(execute,r), 2, report=lambda _:None)
        self.assertEqual(failures, [])
        self.assertEqual(maximum, 2)
        self.assertEqual(set(observed), {r['id'] for r in selected})

    def test_failed_dense_blocks_only_dependents(self):
        from concurrent.futures import ThreadPoolExecutor
        from scheduling import schedule
        selected = manifest()[3:9]
        called = []
        def execute(run):
            called.append(run['id'])
            if run['kind']=='dense' and run['seed']==777:
                raise RuntimeError('test dense failure')
        with ThreadPoolExecutor(max_workers=2) as pool:
            failures = schedule(selected, lambda r:pool.submit(execute,r),2,report=lambda _:None)
        self.assertEqual({f['run'] for f in failures}, {r['id'] for r in selected if r['seed']==777})
        self.assertNotIn('05_additional_final_seed777',called)
        self.assertIn('08_additional_final_seed2025',called)

    def test_cache_lock_waits_without_overlapping(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        import time
        from locking import exclusive_lock
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'shared.lock'
            acquired = threading.Event()
            order=[]
            def first():
                with exclusive_lock(path):
                    order.append('first_start')
                    acquired.set()
                    time.sleep(.05)
                    order.append('first_end')
            def second():
                acquired.wait(2)
                with exclusive_lock(path,wait_for_lock=True):
                    order.append('second_start')
            with ThreadPoolExecutor(max_workers=2) as pool:
                a,b=pool.submit(first),pool.submit(second)
                a.result(timeout=3); b.result(timeout=3)
            self.assertEqual(order,['first_start','first_end','second_start'])


@unittest.skipUnless(TENSOR_TESTS, 'Use --torch in the prepared Python environment')
class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.imports(dict(runtime=dict(device='cpu', matmul_allow_tf32=False,
            cudnn_allow_tf32=True, cpu_threads=2, cuda_memory_fraction=None)))

    def test_sampler_matches_historical_and_nested(self):
        torch, np = runner.torch, runner.np
        cfg = runner.Config
        rows = [dict(filename=f'id{i}', label=i%2) for i in range(1408)]
        features = {r['filename']:np.arange(64*(71+i%75), dtype=np.float32).reshape(64,-1)
                    for i,r in enumerate(rows)}
        ds = runner.data.FullUtteranceDataset(rows, [r['label'] for r in rows], features, cfg, training=True)
        run = next(r for r in manifest() if r['group']=='calibration_size')
        batches, small = runner.sample_calibration(ds, dict(run,calibration_size=160))
        large_batches, large = runner.sample_calibration(ds, dict(run,calibration_size=1280))
        self.assertEqual(small['utterances'], large['utterances'][:160])
        runner.engine.set_seed(123)
        cfg.example_inputs()
        historical = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True,
                        collate_fn=runner.data.collate_full_utterances)
        for i, batch in enumerate(historical):
            for actual, expected in zip(batches[i], batch):
                self.assertTrue(torch.equal(actual, expected))
            if i == 4:
                break
        _, balanced = runner.sample_calibration(ds, dict(run,calibration_size=640,calibration_composition='balanced'))
        self.assertEqual(balanced['class_counts'], {'0':320,'1':320})

    def test_uniform_moments_preserve_gradient_denominator_and_pooling(self):
        torch = runner.torch
        from pruners.attention_afbp import AttentionAwareAFBPPruner
        # Tiny attention detector exercises the real scorer hooks and loss.
        class Tiny(torch.nn.Module):
            aggregation_name = 'attention'
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(1,3,1)
                self.head = torch.nn.Linear(3,1)
            def set_attention_weight_capture(self, enabled):
                pass
            def get_last_segment_attention_weights(self):
                return self.weights
            def forward_utterances(self, x, owners, n, chunk):
                a = self.conv(x).mean((2,3))
                scores = a[:,0]
                out, self.weights = [], torch.empty_like(scores)
                for i in range(n):
                    mask = owners == i
                    w = scores[mask].softmax(0)
                    self.weights[mask] = w.detach()
                    out.append((a[mask]*w[:,None]).sum(0))
                return self.head(torch.stack(out))
        runner.engine.set_seed(7)
        model = Tiny()
        batch = (torch.randn(5,1,4,4), torch.tensor([0,0,1,1,1]), torch.tensor([0.,1.]))
        runner.Config.REVISION_UNIFORM_MOMENTS = False
        learned = AttentionAwareAFBPPruner(runner.Config, [model.conv])
        learned.compute_scores(model, [batch], 1)
        runner.Config.REVISION_UNIFORM_MOMENTS = True
        uniform = AttentionAwareAFBPPruner(runner.Config, [model.conv])
        uniform.compute_scores(model, [batch], 1)
        a, b = learned.raw_score_components[model.conv], uniform.raw_score_components[model.conv]
        self.assertTrue(torch.allclose(a['gradient'], b['gradient'], atol=1e-7))
        self.assertFalse(torch.allclose(a['variance'], b['variance']))
        runner.Config.REVISION_UNIFORM_MOMENTS = False

    def test_epoch_resume_matches_uninterrupted(self):
        torch = runner.torch
        from unittest.mock import patch
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,1),torch.nn.Dropout(.2))
            def forward(self, x):
                return self.layer(x)
        # Local classes are not pickleable; substitute torch Sequential directly.
        x = torch.arange(64*4, dtype=torch.float32).reshape(64,1,2,2)/256
        y = torch.tensor([0.,1.]*32)
        ds = torch.utils.data.TensorDataset(x,y)
        ds.files = [str(i) for i in range(64)]
        def toy_loader(dataset, cfg, training=False):
            return torch.utils.data.DataLoader(dataset,batch_size=32,shuffle=training)
        cfg = {}
        run = dict(manifest()[0], epochs=2)
        with tempfile.TemporaryDirectory() as temp, patch.object(runner,'loader',toy_loader):
            root = Path(temp)
            full, split = root/'full', root/'split'
            full.mkdir(); split.mkdir()
            runner.engine.set_seed(7)
            model = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(4,1),torch.nn.Dropout(.2))
            import copy
            clone = copy.deepcopy(model)
            runner.train(model, ds, ds, cfg, run, full)
            runner.train(clone, ds, ds, cfg, dict(run,epochs=1), split)
            state = torch.load(split/'resume.pt',map_location='cpu',weights_only=False)
            runner.train(state['model'], ds, ds, cfg, run, split, state)
            a = torch.load(full/'resume.pt',weights_only=False,map_location='cpu')
            b = torch.load(split/'resume.pt',weights_only=False,map_location='cpu')
            for name, tensor in a['model'].state_dict().items():
                self.assertTrue(torch.equal(tensor,b['model'].state_dict()[name]))
            clean = lambda history: [{k:v for k,v in row.items() if k!='epoch_seconds'} for row in history]
            self.assertEqual(clean(a['history']),clean(b['history']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
