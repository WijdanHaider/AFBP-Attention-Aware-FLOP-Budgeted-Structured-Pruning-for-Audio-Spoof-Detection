"""Progress tracking must preserve calls/results and survive display I/O errors."""
from pathlib import Path
import random
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from five_seed_progress import JobProgress,QueueProgress,read


class ProgressTests(unittest.TestCase):
    def test_observer_preserves_original_calls_results_and_rng(self):
        calls=[]
        value=(object(),[0,1,0])
        def forward(*args,**kwargs):calls.append((args,kwargs));return value
        runner=SimpleNamespace(engine=SimpleNamespace(forward_labeled_batch=forward))
        model=SimpleNamespace(training=True)
        with tempfile.TemporaryDirectory() as d:
            p=JobProgress(Path(d)/'job.json','test')
            rng=random.getstate()
            with p.observe_forward(runner,'fine_tuning',epochs=5,initial_epoch=2,train_batches=2,dev_batches=1):
                self.assertIs(runner.engine.forward_labeled_batch(model,'batch',device='cpu'),value)
                runner.engine.forward_labeled_batch(model,'batch',device='cpu')
                model.training=False;runner.engine.forward_labeled_batch(model,'batch',device='cpu')
                self.assertEqual(p.state['epoch'],3)
                self.assertAlmostEqual(p.state['fraction'],.6)
            self.assertIs(runner.engine.forward_labeled_batch,forward)
            self.assertEqual(len(calls),3)
            self.assertEqual(calls[0][1],dict(device='cpu'))
            self.assertEqual(random.getstate(),rng)

    def test_codec_resume_counts_existing_utterances(self):
        runner=SimpleNamespace(engine=SimpleNamespace(forward_labeled_batch=lambda *a:(None,[0,1])))
        p=JobProgress(None,'codec')
        with p.observe_forward(runner,'evaluation',initial_utterances=4,utterances=10,before=.2,span=.2,
                               label='mp3_32',stage='codec_mp3_32'):
            runner.engine.forward_labeled_batch(SimpleNamespace(training=False),None)
        self.assertEqual(p.state['utterances'],6)
        self.assertAlmostEqual(p.state['fraction'],.32)
        self.assertIn('mp3_32',p.state['detail'])

    def test_restore_after_forward_failure(self):
        def failure(*args):raise RuntimeError('real forward failure')
        runner=SimpleNamespace(engine=SimpleNamespace(forward_labeled_batch=failure))
        p=JobProgress(None,'job')
        with self.assertRaisesRegex(RuntimeError,'real forward failure'):
            with p.observe_forward(runner,'evaluation',utterances=10):
                runner.engine.forward_labeled_batch(None,None)
        self.assertIs(runner.engine.forward_labeled_batch,failure)

    def test_display_write_failure_does_not_fail_worker(self):
        with patch('five_seed_progress.atomic',side_effect=OSError('temporary sharing violation')):
            p=JobProgress('unused','job');p.update(force=True,stage='training')
        self.assertEqual(p.state['stage'],'training')

    def test_independent_worker_files_and_terminal_failures(self):
        with tempfile.TemporaryDirectory() as d:
            q=QueueProgress(d,'training',['a','b'],2,100)
            q.mark('a','running');q.mark('b','running')
            a=JobProgress(q.path('a'),'a');b=JobProgress(q.path('b'),'b')
            a.update(force=True,fraction=.5,detail='Epoch 12/25')
            b.update(force=True,fraction=.25,detail='Epoch 6/25')
            s=q.snapshot()
            self.assertAlmostEqual(s['percent'],37.5)
            self.assertEqual(s['running'],2)
            q.mark('a','complete');q.mark('b','failed',error='Out of memory')
            s=q.snapshot(final=True)
            self.assertEqual(s['status'],'failed')
            self.assertEqual(s['completed'],1);self.assertEqual(s['failed'],1)
            self.assertEqual(read(Path(d)/'progress.json')['status'],'failed')
            self.assertIn('failed 1',(Path(d)/'progress.log').read_text())


if __name__=='__main__':unittest.main()
