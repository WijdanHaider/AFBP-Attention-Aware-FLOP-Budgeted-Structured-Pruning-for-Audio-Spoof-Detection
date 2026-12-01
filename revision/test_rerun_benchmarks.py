import io
import unittest
from rerun_benchmarks import annotated_query, Tee


class RerunTests(unittest.TestCase):
    def test_process_inventory_preserved_but_not_parsed_as_guard_pid(self):
        raw = '123, python.exe\n456, explorer.exe'
        result = annotated_query(raw)
        self.assertIn('123, python.exe', result)
        self.assertTrue(all(not line.split(',')[0].strip().isdigit() for line in result.splitlines()))

    def test_tee_keeps_console_and_log(self):
        console, log = io.StringIO(), io.StringIO()
        tee = Tee(console, log)
        self.assertEqual(tee.write('failure detail\n'), 15)
        tee.flush()
        self.assertEqual(console.getvalue(), log.getvalue())


if __name__ == '__main__':
    unittest.main()
