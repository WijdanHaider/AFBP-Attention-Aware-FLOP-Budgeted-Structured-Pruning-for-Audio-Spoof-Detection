"""Meaningful reuse/coverage checks; no GPU or ML dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch
from manifest import manifest
from fresh_calibration import fresh_manifest
from five_seed_plan import plan,targets,matching,KNOBS
from five_seed_collect import collect


class FiveSeedTests(unittest.TestCase):
    def test_reporting_budget_supports_codec_subprocess_timeout(self):
        from five_seed_reports import Budget
        from finish_audio import command
        self.assertEqual(command([sys.executable,'-c','print(7)'],Budget()).strip(),'7')

    def test_shared_artifact_directory_retries_transient_windows_error(self):
        from five_seed_artifacts import mkdir_shared
        with patch.object(Path,'mkdir',side_effect=[PermissionError('busy'),None]) as create:
            with patch('five_seed_artifacts.time.sleep'):
                mkdir_shared(Path('unused'))
        self.assertEqual(create.call_count,2)

    def fixture(self,root):
        root=Path(root);out=root/'outputs';out.mkdir()
        for run in manifest():
            if run['group']=='calibration_size':continue
            d=out/run['id'];d.mkdir()
            (d/'configuration.json').write_text(json.dumps(dict(run=run)))
            (d/'complete.json').write_text('{}')
            if run['kind']=='prune':(d/'calibration.json').write_text('{}')
        for run in fresh_manifest():
            d=out/'fresh_calibration_v1'/run['id'];d.mkdir(parents=True)
            (d/'configuration.json').write_text(json.dumps(dict(run=run)))
            (d/'complete.json').write_text('{}');(d/'calibration.json').write_text('{}')
        return dict(paths=dict(output_root=str(out),checkpoint_root=str(root/'checkpoints')),
                    checkpoints={m:m+'/seed_{seed}/'+('baseline.pth' if m=='dense' else 'pruned_full_model.pt')
                                 for m in ('dense','final','global')})

    def test_coverage_and_exact_missing_work(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=self.fixture(d)
            main=plan(cfg,'main');full=plan(cfg,'all')
            self.assertEqual((main['targets'],main['new_training_runs']),(50,14))
            self.assertEqual((full['targets'],full['new_training_runs']),(115,56))
            agreed=plan(cfg,'agreed')
            self.assertEqual((agreed['targets'],agreed['new_training_runs']),(70,22))
            self.assertEqual({x['run']['group'] for x in agreed['items']},
                             {'dense','final','global','l1norm','snip','taylor','afbp','attention_afbp',
                              'global_l1norm','global_snip','continuation','uniform','budget20','budget50'})
            self.assertEqual(len({x['id'] for x in targets()}),115)
            groups={r['group'] for r in targets()}
            for g in groups:self.assertEqual(sum(r['group']==g for r in targets()),5)

    def test_no_reuse_across_changed_recipe(self):
        target=next(r for r in targets() if r['group']=='variance' and r['seed']==777)
        wrong=dict(target,lr=1e-3)
        self.assertIsNone(matching(target,[(wrong,Path('unused'),{})]))

    def test_missing_completed_dense_is_not_retrained(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=self.fixture(d)
            p=next(Path(cfg['paths']['output_root']).glob('04_*/complete.json'));p.unlink()
            with self.assertRaisesRegex(RuntimeError,'Cannot locate completed dense seed 777'):
                plan(cfg)

    def test_collector_uses_paired_seeds_and_flags_incomplete_scope(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for group in ('final','global'):
                for i,seed in enumerate((42,123,2024,777,2025)):
                    out=root/'clean_evaluation'/f'{group}_{seed}';out.mkdir(parents=True)
                    eer=.05+i*.001+(0 if group=='final' else .002)
                    row=dict(id=out.name,group=group,seed=seed,eer=eer,eer_percent=eer*100,
                             roc_auc=.98,parameters=100,flops=200,
                             identity=dict(protocol=dict(sha256='same'),feature_cache_sha256='same'))
                    (out/'report.json').write_text(json.dumps(row))
            collect(root)
            report=json.loads((root/'summary_coverage.json').read_text())
            paired=next(r for r in report['paired'] if r['metric']=='eer_percentage_points')
            self.assertEqual(paired['n_training_seeds'],5)
            self.assertAlmostEqual(paired['mean_difference'],-.2)
            self.assertAlmostEqual(paired['ci95_upper'],-.2)
            self.assertFalse(report['all_clean_settings_complete'])


if __name__=='__main__':unittest.main()
