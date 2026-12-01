import ast
from pathlib import Path
import tempfile
import unittest
from finish_core import write_json
from benchmark_recovery import classify_processes,idle_policy,completed,owned_launcher_chain


class RecoveryTests(unittest.TestCase):
    def test_windows_redirector_ancestor_is_owned_but_sibling_is_not(self):
        args=['python','benchmark_recovery.py','run','--config','C:/study/config.yaml']
        processes=[dict(pid=100,ppid=101,cmdline=args),dict(pid=101,ppid=102,cmdline=args),
                   dict(pid=102,ppid=999,cmdline=args),dict(pid=103,ppid=102,cmdline=args)]
        self.assertEqual(owned_launcher_chain(processes,100,101,'C:/study/config.yaml'),{100,101,102})

    def test_unrelated_ancestor_is_not_exempt(self):
        processes=[dict(pid=101,ppid=102,cmdline=[]),
                   dict(pid=102,ppid=999,cmdline=['python','benchmark_recovery.py','run','--config','other.yaml'])]
        self.assertEqual(owned_launcher_chain(processes,100,101,'config.yaml'),{100,101})

    def test_windows_desktop_contexts_are_not_research_workers(self):
        raw='100, C:\\Windows\\explorer.exe\n101, C:\\Apps\\chrome.exe\n102, [Insufficient Permissions]\n'
        processes=[dict(pid=100,name='explorer.exe',cmdline=['explorer.exe']),dict(pid=101,name='chrome.exe',cmdline=['chrome.exe'])]
        report=classify_processes(raw,processes,{999})
        self.assertEqual(report['blocked_workloads'],[])
        self.assertEqual(report['unresolved_contexts'],[{'pid':102,'name':'[Insufficient Permissions]'}])
        self.assertEqual(idle_policy([2,3,2],[1,2,3],'cuda:0',report['blocked_workloads']),[])

    def test_foreign_gpu_python_context_is_still_blocked(self):
        report=classify_processes('200, python.exe',[dict(pid=200,name='python.exe',cmdline=['python','other.py'])],{999})
        self.assertTrue(report['blocked_workloads'])
        self.assertTrue(idle_policy([1,1,1],[0,0,0],'cuda:0',report['blocked_workloads']))

    def test_cpu_preparation_and_encoding_block_even_without_gpu_context(self):
        report=classify_processes('',[dict(pid=200,name='python.exe',cmdline=['python','parallel_runner.py','worker']),
                                     dict(pid=300,name='ffmpeg.exe',cmdline=['ffmpeg.exe'])],{999})
        self.assertEqual({r['pid'] for r in report['blocked_workloads']},{200,300})

    def test_current_worker_and_controller_are_allowed(self):
        processes=[dict(pid=p,name='python.exe',cmdline=['python','benchmark_recovery.py','worker']) for p in (100,101)]
        report=classify_processes('100, python.exe\n101, python.exe',processes,{100,101})
        self.assertEqual(report['blocked_workloads'],[])

    def test_busy_machine_and_missing_gpu_telemetry_do_not_pass(self):
        self.assertTrue(idle_policy([90,80,70],[0,0,0],'cpu',[]))
        self.assertTrue(idle_policy([1,1,1],[70,80,90],'cuda:0',[]))
        self.assertTrue(idle_policy([1,1,1],[],'cuda:0',[]))
        self.assertEqual(idle_policy([1,1,1],[],'cpu',[]),[])

    def test_skipping_requires_matching_completed_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'benchmarks/model_cpu'
            write_json(path/'report.json',dict(checkpoint_sha256='hash',device='cpu',summary=[{'p50':1}]))
            cfg={'output_root':root}; entry={'id':'model','checkpoint_sha256':'hash'}
            self.assertFalse(completed(cfg,entry,'cpu'))
            (path/'utterances.csv').write_text('id,total_s\n')
            self.assertTrue(completed(cfg,entry,'cpu'))
            self.assertFalse(completed(cfg,dict(entry,checkpoint_sha256='other'),'cpu'))

    def test_no_training_or_evaluation_campaign_calls(self):
        path=Path(__file__).parent/'benchmark_recovery.py'
        text=path.read_text(encoding='utf-8'); compile(text,str(path),'exec')
        forbidden={'train','fit','backward','prune','sample_calibration','sample_fresh','score_job'}
        calls={n.func.attr for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
        self.assertFalse(calls & forbidden)


if __name__=='__main__': unittest.main()
