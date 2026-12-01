"""Small artifact/launcher checks without datasets, ML libraries or checkpoints."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import benchmark
import finish_core
sys.path.insert(0,str(HERE.parent))
import run_experiment


class ToolTests(unittest.TestCase):




    def test_paper_default_method_is_final_attention_flop_budgeted(self):
        cmd=run_experiment.commands('afbp',Path('data'),Path('cache'),Path('outputs'),[123])
        self.assertEqual(len(cmd),1)
        self.assertIn('matched_flop_global_attention_afbp',cmd[0])
        self.assertNotIn('global_afbp',cmd[0])

    def test_comparison_frontend_has_paper_controls_and_no_unrelated_methods(self):
        cmds=run_experiment.commands('main_comparison',Path('data'),Path('cache'),Path('outputs'),[42,123])
        self.assertEqual(len(cmds),10)
        flat=[x for cmd in cmds for x in cmd]
        for method in ('matched_flop_global_attention_afbp','global_afbp','global_l1norm','global_snip','l1norm','snip','taylor'):
            self.assertIn(method,flat)
        self.assertFalse(set(flat)&{'fpgm','grasp','slimming','unstructured','afbp_native'})

    def test_recorded_width_and_cost_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/'runs'/'seed123'
            run.mkdir(parents=True)
            (run/'pruning.json').write_text(json.dumps(dict(original_widths={'a':32},retained_widths={'a':8})))
            (run/'stage_timing.json').write_text(json.dumps(dict(calibration_selection_seconds=1.25,score_components_reused=True)))
            p=subprocess.run([sys.executable,str(HERE/'export_artifacts.py'),'--runs',str(root/'runs'),
                              '--output',str(root/'export')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertIn('0.25',(root/'export'/'retained_widths.csv').read_text())
            self.assertIn('score_components_reused',(root/'export'/'pruning_costs.csv').read_text())
            # Reruns cannot silently overwrite the export.
            p=subprocess.run([sys.executable,str(HERE/'export_artifacts.py'),'--runs',str(root/'runs'),
                              '--output',str(root/'export')],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)

    def test_empty_export_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=subprocess.run([sys.executable,str(HERE/'export_artifacts.py'),'--runs',tmp,
                              '--output',str(Path(tmp)/'export')],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0)
            self.assertIn('No recorded',p.stderr)

    def test_standalone_launch_records_shared_sample_and_dispatches_sequentially(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/'deployment.yaml'
            config.write_text('mocked parser')
            (root/'weights').mkdir()
            (root/'weights'/'model.pt').write_bytes(b'trusted fixture')
            models=[dict(id=f'final_{s}',family='final',seed=s,checkpoint='weights/model.pt',format='full_model') for s in (42,123)]
            cfg=dict(dataset_root='dataset',audio_eval='dataset/audio',cpu_threads=8,warmups=5,repetitions=3,sample_size=3,models=models)
            rows=[dict(id=f'u{i}',label=i%2,attack='-') for i in range(5)]
            called=[]
            def dispatch(args,check):
                self.assertTrue(check)
                called.append(json.loads(Path(args[-1]).read_text()))
            modules={'yaml':types.SimpleNamespace(safe_load=lambda s:cfg),
                     'soundfile':types.SimpleNamespace(info=lambda path:types.SimpleNamespace(channels=1,samplerate=16000,frames=16000*(int(path.stem[1:])+1)))}
            with patch.dict(sys.modules,modules),patch.object(finish_core,'protocol',return_value=(rows,'protocol_hash')),\
                 patch.object(benchmark.subprocess,'run',side_effect=dispatch),\
                 patch.object(sys,'argv',['benchmark','--config',str(config),'--output',str(root/'reports')]),\
                 contextlib.redirect_stdout(io.StringIO()):
                benchmark.main()
            self.assertEqual(len(called),2)
            self.assertEqual(called[0]['sample_sha256'],called[1]['sample_sha256'])
            self.assertEqual([r['id'] for r in called[0]['rows']],['u0','u2','u4'])
            self.assertEqual(called[0]['cfg']['benchmark_repetitions'],3)
            self.assertEqual(called[0]['cfg']['base']['runtime']['cpu_threads'],8)
            self.assertTrue(called[0]['entry']['checkpoint_sha256'])


if __name__=='__main__':
    unittest.main()
