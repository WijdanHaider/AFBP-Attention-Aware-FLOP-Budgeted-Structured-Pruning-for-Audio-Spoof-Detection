"""Small synthetic checks; --runtime adds codec/metric checks in prepared venv."""
import ast
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import finish_core as core
import finish_analysis as analysis
import finish_audio as audio
import reviewer_finish as queue

RUNTIME='--runtime' in sys.argv
if RUNTIME: sys.argv.remove('--runtime')


class FinishTests(unittest.TestCase):
    def rows(self):
        return [dict(id=f'g{i:05}',label=0,attack='-') for i in range(7000)]+[
            dict(id=f'a{a}_{i:05}',label=1,attack=f'A{a:02}') for a,count in ((7,1000),(8,2000),(9,3000),(10,4000)) for i in range(count)]

    def test_subset_balance_proportions_and_determinism(self):
        rows=self.rows()
        a=core.subset(rows,12000,20261125)
        b=core.subset(list(reversed(rows)),12000,20261125)
        self.assertEqual(a,b)
        self.assertEqual(sum(r['label'] for r in a['rows']),6000)
        self.assertEqual(len({r['id'] for r in a['rows']}),12000)
        self.assertEqual(a['attack_counts'],{'-':6000,'A07':600,'A08':1200,'A09':1800,'A10':2400})
        small=core.subset(rows,6000,20261125)
        self.assertEqual(sum(r['label'] for r in small['rows']),3000)
        with self.assertRaises(ValueError): core.subset(rows,3000,0)

    def test_score_transactions_and_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'scores.sqlite'
            store=core.Scores(path)
            store.bind('job',{'checkpoint':'a'})
            store.put('job',[('x',0,.1)])
            with self.assertRaises(Exception): store.put('job',[('y',1,.9),('x',0,.2)])
            self.assertEqual(store.get('job'),{'x':(0,.1)})
            store.close()
            resumed=core.Scores(path)
            self.assertEqual(resumed.get('job'),{'x':(0,.1)})
            with self.assertRaises(ValueError): resumed.bind('job',{'checkpoint':'b'})
            with self.assertRaises(ValueError): resumed.put('job',[('y',1,float('nan'))])
            resumed.close()

    def test_budget_deadline_persists_across_resume(self):
        with tempfile.TemporaryDirectory() as root, patch.object(core.time,'time',return_value=100):
            path=Path(root)/'budget.json'
            budget=core.Budget(path,1,reserve=10)
            self.assertEqual(budget.remaining(),3600)
            budget.check(3500)
            with self.assertRaises(core.BudgetStop): budget.check(3595)
            with patch.object(core.time,'time',return_value=3701):
                resumed=core.Budget(path,24)
                self.assertEqual(resumed.remaining(),0)
                with self.assertRaises(core.BudgetStop): resumed.check()

    def test_length_sample_includes_extremes_and_unique_ids(self):
        rows=[dict(id=str(i)) for i in range(1000)]
        selected=core.stratified_lengths(rows,{str(i):i+1 for i in range(1000)},120)
        self.assertEqual((selected[0]['id'],selected[-1]['id']),('0','999'))
        self.assertEqual(len({r['id'] for r in selected}),120)

    def test_paired_interval_unit_and_sample_sd(self):
        result=analysis.paired_seed_ci([1.,2.,3.])
        self.assertEqual(result['n'],3)
        self.assertEqual(result['mean'],2)
        self.assertAlmostEqual(result['low'],2-4.3026527297/(3**.5))
        self.assertEqual(analysis.mean_sd([1,3])['sample_sd'],2**.5)
        self.assertIsNone(analysis.mean_sd([1])['sample_sd'])

    def test_native_aasist_preprocessing(self):
        import numpy as np
        x=np.array([1.,2.,3.])
        np.testing.assert_array_equal(audio.native_aasist_pad(x,8),[1,2,3,1,2,3,1,2])
        np.testing.assert_array_equal(audio.native_aasist_pad(np.arange(10),4),[0,1,2,3])

    def test_aasist_resolution_avoids_github_api(self):
        commit='a'*40
        with patch.object(audio,'command',return_value=commit+'\trefs/heads/main\n'),patch.object(audio.urllib.request,'urlopen',side_effect=AssertionError('No API request allowed')):
            self.assertEqual(audio.resolve_aasist_commit({}),(commit,'git_ls_remote'))
        self.assertEqual(audio.resolve_aasist_commit({'aasist_commit':commit}),(commit,'explicit_config_pin'))
        with self.assertRaises(ValueError): audio.resolve_aasist_commit({'aasist_commit':'main'})
        import io
        with patch.object(audio,'command',side_effect=FileNotFoundError('git not installed')):
            with patch.object(audio.urllib.request,'urlopen',return_value=io.BytesIO(
                    ('<script>{"currentOid":"'+commit+'"}</script>').encode())) as fetch:
                self.assertEqual(audio.resolve_aasist_commit({}),(commit,'public_web_metadata'))
                self.assertNotIn('api.github.com',fetch.call_args.args[0].full_url)

    def test_score_labels_ids_are_checked(self):
        rows=[dict(id='a',label=1)]
        with self.assertRaises(ValueError): core.check_scores({'a':(0,.4)},rows)
        with self.assertRaises(ValueError): core.check_scores({'b':(1,.4)},rows)

    def test_export_contains_reports_and_codec_manifests_only(self):
        import zipfile
        with tempfile.TemporaryDirectory() as root:
            output,work=Path(root)/'reports',Path(root)/'work'
            output.mkdir(); (output/'metrics.json').write_text('{}')
            for name in ('model.pt','cache.pkl','feature.npy','audio.wav','progress.sqlite'):
                (output/name).write_bytes(b'not for export')
            meta=work/'audio/mp3_32/x.json'; meta.parent.mkdir(parents=True); meta.write_text('{}')
            meta.with_suffix('.wav').write_bytes(b'not for export')
            feature=work/'features/hash/clean/x.json'; feature.parent.mkdir(parents=True); feature.write_text('{}')
            feature.with_suffix('.npy').write_bytes(b'not for export')
            archive=Path(root)/'results.zip'
            queue.export(dict(output_root=str(output),work_root=str(work)),archive)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()),{'metrics.json','codec_artifact_manifests/mp3_32/x.json',
                    'feature_provenance_manifests/hash/clean/x.json','RESULTS_EXPORT_MANIFEST.json'})

    def test_no_training_calls_and_all_source_compiles(self):
        root=Path(__file__).parent
        forbidden={'train','backward','fit','step','zero_grad','sample_calibration','sample_fresh','prune','compute_scores'}
        for p in [*root.glob('finish*.py'),root/'reviewer_finish.py']:
            text=p.read_text(encoding='utf-8')
            compile(text,str(p),'exec')
            tree=ast.parse(text)
            calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
            self.assertFalse(calls & forbidden,(p,calls & forbidden))

    def test_composition_reference_allows_intended_different_ids(self):
        import copy
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            common=[dict(utterance_id=f'id{i}',label=i%2,starts=[i],segment_frames=64) for i in range(640)]
            run=dict(id='fresh_default_640',group='fresh_calibration',study='fresh_calibration_v1',
                calibration_size=640,calibration_composition='natural',epochs=25,lr=1e-5)
            config=dict(run=run,code={'authoritative/data.py':'abc'},inputs={
                'feature_cache':{'sha256':'f'},'train':{'sha256':'t'},'dev':{'sha256':'d'}},
                environment=dict(dtype='float32',amp=False,matmul_tf32=False,cudnn_tf32=True),
                machine_config={'loader':{'workers':0}})
            entries=[]
            for name,group in [('fresh_default_640','fresh_calibration'),('balanced','calibration_composition')]:
                directory=root/name; directory.mkdir()
                c=copy.deepcopy(config); c['run'].update(id=name,group=group)
                records=common if name=='fresh_default_640' else common[:10]+[
                    dict(utterance_id=f'other{i}',label=i%2,starts=[i],segment_frames=64) for i in range(630)]
                if name=='balanced': c['run']['calibration_composition']='balanced'
                core.write_json(directory/'configuration.json',c)
                core.write_json(directory/'calibration.json',dict(utterances=records,composition='natural' if name=='fresh_default_640' else 'balanced',
                    class_counts={'0':320,'1':320}))
                core.write_json(directory/'starting_checkpoint.json',{'sha256':'dense-original'})
                entries.append(dict(id=name,group=group,seed=123,directory=str(directory)))
            result=analysis.references({'output_root':str(root/'reports')},entries)
            self.assertEqual(len(result),1)
            self.assertTrue(result[0]['eligible'])
            self.assertFalse(result[0]['historical_provenance_verified'])
            self.assertEqual(result[0]['shared_utterances'],10)

    def test_real_export_inventory_matches_24_plus_fresh_and_historical(self):
        root=Path(__file__).resolve().parent.parent/'Results ICCI Reviewer Experiments 1/evaluation_audit_v1'
        if not root.exists(): self.skipTest('Local supplied export not present')
        reports=core.read_json(root/'results.json')
        self.assertEqual(len(reports),30)
        self.assertTrue(all(r['status']=='evaluated' for r in reports))
        self.assertEqual({r['run_id'] for r in reports if r['protocol_id']=='historical'},
                         {'dense123','final123','global123'})

    def test_analysis_separates_seed_counts_and_uses_only_dev_threshold(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            rows=[dict(id='g0',label=0,attack='-'),dict(id='g1',label=0,attack='-'),
                  dict(id='s0',label=1,attack='A07'),dict(id='s1',label=1,attack='A08')]
            entries=[]
            for family in ('dense','final','global'):
                for seed in (42,123,2024):
                    name=family+str(seed)
                    entries.append(dict(id=name,family=family,seed=seed,group='historical_main',benchmark=False))
                    for split in ('eval','dev'):
                        directory=root/'scores'/f'{name}__{split}__clean'
                        core.table(directory/'scores.csv',[dict(utterance_id=r['id'],spoof_label=r['label'],
                            spoof_score=[.1,.3,.6,.8][i]) for i,r in enumerate(rows)])
                        core.write_json(directory/'report.json',dict(id=name,family=family,seed=seed,split=split,
                            condition='clean',checkpoint_sha256='x',metrics=dict(n=4,eer=.1,roc_auc=.9,
                            eer_threshold=.4 if split=='dev' else .9)))
            cfg=dict(output_root=str(root),base={'runtime':{'device':'cuda:0'}},bootstrap_repetitions=0)
            with patch.object(analysis,'metrics',return_value=dict(eer=.1,roc_auc=.9)),patch.object(analysis,'make_plots'):
                analysis.analyze(cfg,entries,rows,rows)
            with (root/'tables/main_3_seed.csv').open(newline='') as f:
                self.assertTrue(all(r['status']=='complete' and r['actual_n']=='3' for r in csv.DictReader(f)))
            with (root/'tables/main_5_seed.csv').open(newline='') as f:
                self.assertTrue(all(r['status'].startswith('incomplete') and r['actual_n']=='3' for r in csv.DictReader(f)))
            with (root/'tables/attack_specific.csv').open(newline='') as f:
                for r in csv.DictReader(f):
                    self.assertEqual(float(r['threshold']),.4)
                    self.assertEqual(r['genuine_count'],'2')

    @unittest.skipUnless(RUNTIME,'Use --runtime in the existing RTX venv')
    def test_metric_orientation(self):
        rows=[dict(id=str(i),label=i//2) for i in range(4)]
        good={str(i):(i//2,[.1,.2,.8,.9][i]) for i in range(4)}
        bad={i:(y,1-s) for i,(y,s) in good.items()}
        self.assertEqual(core.metrics(good,rows)['eer'],0)
        self.assertEqual(core.metrics(good,rows)['roc_auc'],1)
        self.assertEqual(core.metrics(bad,rows)['roc_auc'],0)

    @unittest.skipUnless(RUNTIME,'Use --runtime; FFmpeg and ffprobe must be on PATH')
    def test_real_codec_alignment_and_shared_artifact_reuse(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            t=np.arange(32000)/16000
            wave=.2*np.sin(2*np.pi*(200*t+300*t*t))+.05*np.sin(2*np.pi*1300*t)
            sf.write(root/'x.flac',wave,16000,subtype='PCM_16')
            cfg=dict(ffmpeg='ffmpeg',ffprobe='ffprobe',work_root=str(root/'work'),audio_roots={'eval':str(root)})
            cfg['ffmpeg_provenance']=audio.ffmpeg_info(cfg)
            for condition in core.CONDITIONS:
                result=audio.transform(cfg,{'id':'x'},condition)
                self.assertEqual(len(audio.read_wave(result)),len(wave))
                self.assertEqual(result,audio.transform(cfg,{'id':'x'},condition))


if __name__=='__main__': unittest.main()
