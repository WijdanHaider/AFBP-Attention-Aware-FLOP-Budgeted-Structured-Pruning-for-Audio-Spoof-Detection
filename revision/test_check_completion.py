import csv
import tempfile
from pathlib import Path
import unittest
import check_completion as checker
from finish_core import digest


class CompletionTests(unittest.TestCase):
    def scores(self, rows, count=2, labels=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scores.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['utterance_id', 'spoof_label', 'spoof_score'])
                writer.writerows(rows)
            return checker.check_scores(path, count, labels)

    def test_valid(self):
        self.assertEqual(self.scores([('a', 0, -.1), ('b', 1, .8)], labels={'a': 0, 'b': 1}), 1)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.scores([('a', 0, .1), ('a', 1, .8)])

    def test_partial(self):
        with self.assertRaises(ValueError):
            self.scores([('a', 0, .1)])

    def test_wrong_labels(self):
        with self.assertRaises(ValueError):
            self.scores([('a', 0, .1), ('b', 1, .8)], labels={'a': 1, 'b': 0})

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            self.scores([('a', 0, 'nan'), ('b', 1, .8)])

    def test_digest_matches_study(self):
        rows = [dict(id='sample', label=1, attack='A07')]
        self.assertEqual(checker.digest(rows), digest(rows))

    def test_missing_inventory_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                checker.audit(Path(directory))


if __name__ == '__main__':
    unittest.main()
