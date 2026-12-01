"""No model evaluation: concurrent transactions, DAG resources and compatibility."""
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
import ast
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from finish_core import Scores,BudgetStop,write_json
from parallel_workers import ConcurrentScores,install_artifact_locks
from parallel_schedule import schedule
import parallel_runner as runner


def write_scores(args):
    path,index=args
    store=ConcurrentScores(path)
    job=f'job{index}'
    try:
        store.bind(job,{'checkpoint':str(index)})
        for batch in range(4):
            store.put(job,[(f'{batch}_{i}',i%2,i/10) for i in range(10)])
        return len(store.get(job))
    finally: store.close()


class ParallelTests(unittest.TestCase):
    def test_multi_process_writers_keep_all_committed_scores(self):
        with tempfile.TemporaryDirectory() as root:
            path=str(Path(root)/'progress.sqlite')
            initial=Scores(path); initial.bind('old',{'source':'original'}); initial.put('old',[('old_id',0,.1)]); initial.close()
            with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
                results=list(pool.map(write_scores,[(path,i) for i in range(6)]))
            self.assertEqual(results,[40]*6)
            final=Scores(path)
            self.assertEqual(final.get('old'),{'old_id':(0,.1)})
            for i in range(6): self.assertEqual(len(final.get(f'job{i}')),40)
            final.close()

    def test_resource_limits_dependencies_and_preparation_overlap(self):
        tasks=[dict(id='prep0',resource='cpu'),dict(id='prep1',resource='cpu')]+[
            dict(id=f'g{i}',resource='gpu',dependencies=['prep0']) for i in range(4)]
        state={}; counts={'cpu':0,'gpu':0}; peaks=dict(counts); events=[]; lock=threading.Lock()
        def job(t):
            with lock:
                counts[t['resource']]+=1; peaks[t['resource']]=max(peaks[t['resource']],counts[t['resource']]); events.append(('start',t['id']))
                if t.get('dependencies'): self.assertIn(('end','prep0'),events)
            time.sleep(.04 if t['resource']=='cpu' else .07)
            with lock: counts[t['resource']]-=1; events.append(('end',t['id']))
        with ThreadPoolExecutor(max_workers=3) as pool:
            schedule(tasks,lambda t:pool.submit(job,t),dict(cpu=1,gpu=2),state,lambda *x:None,lambda t:None)
        self.assertEqual(peaks,dict(cpu=1,gpu=2))
        self.assertTrue(all(s['status']=='complete' for s in state.values()))
        self.assertLess(events.index(('start','g0')),events.index(('end','prep1')))

    def test_failure_blocks_only_dependent_tasks(self):
        tasks=[dict(id='prep',resource='cpu'),dict(id='gpu',resource='gpu',dependencies=['prep']),dict(id='other',resource='gpu')]
        state={}
        def job(t):
            if t['id']=='prep': raise RuntimeError('codec failed')
        with ThreadPoolExecutor(max_workers=2) as pool:
            schedule(tasks,lambda t:pool.submit(job,t),dict(cpu=1,gpu=2),state,lambda *x:None,lambda t:None)
        self.assertEqual(state['prep']['status'],'failed')
        self.assertEqual(state['gpu']['status'],'blocked_dependency')
        self.assertEqual(state['other']['status'],'complete')

    def test_budget_denial_does_not_launch_work(self):
        state={}
        def denied(t): raise BudgetStop('deadline')
        schedule([dict(id='x',resource='gpu')],lambda t:self.fail('should not submit'),dict(cpu=1,gpu=2),state,lambda *x:None,denied)
        self.assertEqual(state['x']['status'],'omitted_budget')

    def test_completed_original_jobs_are_skipped(self):
        state={'old':{'status':'complete'}}
        schedule([dict(id='old',resource='gpu')],lambda t:self.fail('completed work rerun'),dict(cpu=1,gpu=2),state,lambda *x:None,lambda t:None)

    def test_new_files_do_not_enter_original_source_fingerprint(self):
        root=Path(__file__).parent
        original_sources={p.name for p in root.glob('finish*.py')}|{'reviewer_finish.py','run.py','evaluate.py'}
        self.assertFalse(set(runner.extension_hashes()) & original_sources)

    def test_ram_guard_can_reduce_two_evaluators_to_one(self):
        with patch.dict(sys.modules,{'psutil':SimpleNamespace(virtual_memory=lambda:SimpleNamespace(available=3*1024**3))}):
            n,report=runner.available_gpu_slots({'feature_cache_hashes':{}},2,4)
            self.assertEqual(n,1); self.assertEqual(report['requested'],2)

    def test_queue_has_preparation_dependencies_and_exclusive_benchmarks(self):
        with tempfile.TemporaryDirectory() as root:
            write_json(Path(root)/'manifests/subset.json',{'n':6000})
            entries=[dict(id=f'{f}123',family=f,seed=123,group='historical_main',available=True,benchmark=True) for f in ('dense','final','global')]
            entries.append(dict(id='aasist_l_released',family='aasist',seed=None,group='released_single_checkpoint',available=True,benchmark=True))
            cfg=dict(output_root=root,protocol_hashes={'dev':'x'},base={'runtime':{'device':'cuda:0'}},benchmark_repetitions=3)
            pilot=dict(rates={},fallback_gpu_rate=.01,verified_clean_reuse_ids=[])
            pp=dict(gpu_contention_multiplier=1.,prep_workers=4,preprocessing={},prep_rates={c:{'amortized_seconds_per_utterance':.01} for c in runner.CONDITIONS})
            phases,benchmarks,optional=runner.tasks_for(cfg,entries,pilot,pp)
            self.assertTrue(all(t['kind']!='benchmark' for phase in phases for t in phase))
            self.assertTrue(all(t['kind']=='benchmark' for t in benchmarks))
            self.assertEqual(len(benchmarks),8)
            for t in phases[1]:
                if t['kind']=='score': self.assertEqual(t['dependencies'],['prepare__'+t['condition']])
            self.assertEqual(len(optional),5)

    def test_parallel_source_compiles_and_has_no_training_calls(self):
        forbidden={'train','backward','fit','step','zero_grad','sample_calibration','sample_fresh','prune','compute_scores'}
        for name in runner.extension_hashes():
            p=Path(__file__).parent/name
            value=p.read_text(encoding='utf-8'); compile(value,str(p),'exec')
            calls={n.func.attr for n in ast.walk(ast.parse(value)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
            self.assertFalse(calls & forbidden)

    def test_shared_waveform_lock_covers_different_feature_profiles(self):
        import finish_audio as audio
        counts=[0,0]
        lock=threading.Lock()
        def transform(*args):
            with lock: counts[0]+=1; counts[1]=max(counts)
            time.sleep(.03)
            with lock: counts[0]-=1
            return 'same_waveform'
        def features(cfg,row,condition,p,budget=None):
            return audio.transform(cfg,row,condition,budget)
        with tempfile.TemporaryDirectory() as root,patch.object(audio,'transform',transform),patch.object(audio,'features',features),patch.object(audio,'_parallel_locks_installed',False,create=True):
            install_artifact_locks()
            cfg={'work_root':root}; row={'id':'fixed_id'}
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=[pool.submit(audio.features,cfg,row,'mp3_32',{'profile':p}) for p in ('a','b')]
                self.assertEqual([f.result() for f in results],['same_waveform']*2)
            self.assertEqual(counts[1],1)

    def test_previous_worker_is_detected_without_killing_processes(self):
        cfg={'config_path':str(Path('machine.finish.RTX5090.v2.yaml').resolve())}
        process=SimpleNamespace(info={'pid':999999,'cmdline':['python','reviewer_finish.py','worker','--config',cfg['config_path']]})
        fake=SimpleNamespace(process_iter=lambda *a:[process],Error=RuntimeError)
        with patch.dict(sys.modules,{'psutil':fake}):
            with self.assertRaisesRegex(RuntimeError,'Existing experiment worker'):
                runner.check_no_old_workers(cfg)

    def test_spawned_score_worker_initializes_before_reuse(self):
        import finish_core
        import parallel_workers as workers
        events=[]
        def initialize(cfg): events.append('initialized')
        def scoring(*args):
            self.assertEqual(events[:2],['initialized','store'])
            events.append('score'); return 'ok'
        def store(*args):
            events.append('store')
            return SimpleNamespace(close=lambda:events.append('closed'))
        with tempfile.TemporaryDirectory() as root,patch.dict(sys.modules,{'finish_models':SimpleNamespace(initialize=initialize,score_job=scoring)}),patch.object(finish_core,'protocol',return_value=([], 'protocol')),patch.object(workers,'ConcurrentScores',side_effect=store),patch.object(workers,'install_artifact_locks'):
            cfg=dict(output_root=root,budget_hours=24,analysis_reserve_seconds=600,base={'paths':{'dataset_root':root}})
            self.assertEqual(workers.worker(cfg,dict(kind='score',split='eval',condition='clean',model={})), 'ok')
            self.assertEqual(events,['initialized','store','score','closed'])

    def test_hotfix_compatibility_is_narrow_and_preserves_deadline(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            output=root/'reports'
            write_json(output/'budget.json',{'deadline_utc_epoch':1234})
            write_json(output/'manifests/subset.json',{'n':6000,'ids':['unchanged']})
            before=(output/'budget.json').read_bytes(),(output/'manifests/subset.json').read_bytes()
            old={'worker':'old'}; new={'worker':'new'}
            write_json(root/'parallel_hotfix_compat.json',dict(approved_from=[old],approved_to=new,reason='initialize runtime only'))
            with patch.object(runner,'HERE',root),patch.object(runner,'extension_hashes',return_value=new):
                runner.verify_extension_version({'output_root':str(output)},old)
                with self.assertRaises(ValueError): runner.verify_extension_version({'output_root':str(output)},{'worker':'unrecognized'})
            self.assertEqual(before,((output/'budget.json').read_bytes(),(output/'manifests/subset.json').read_bytes()))


if __name__=='__main__': unittest.main()
