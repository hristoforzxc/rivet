"""Run project tests through the real disposable workspace check."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from rivet.preview import run_tests
from rivet.workspace import Workspace


class PreviewTests(unittest.TestCase):
    def project(self, files):
        with TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            workspace = Workspace(root)
            for path, source in files.items():
                workspace.write(path, dedent(source))
            report = run_tests(workspace)
            self.assertEqual(list(root.iterdir()), [])
            return report

    def test_same_basename_runs_once_per_file_with_sibling_helpers(self):
        for package in (False, True):
            with self.subTest(package=package):
                files = {
                    'test_math.py': '''
                        import unittest
                        from pathlib import Path
                        class Root(unittest.TestCase):
                            def test_root(self):
                                Path('root.ran').touch(exist_ok=False)
                    ''',
                    'tests/helpers.py': 'answer = 42',
                    'tests/test_math.py': f'''
                        import unittest
                        from pathlib import Path
                        from {'.' if package else ''}helpers import answer
                        class Nested(unittest.TestCase):
                            def test_nested(self):
                                Path('nested.ran').touch(exist_ok=False)
                                self.assertEqual(answer, 42)
                    ''',
                }
                if package:
                    files['tests/__init__.py'] = ''
                report = self.project(files)
                self.assertTrue(report['ok'], report['output'])
                self.assertIn('Ran 2 tests', report['output'])

    def test_root_tests_module_can_coexist_with_a_tests_folder(self):
        source = '''
            import unittest
            from pathlib import Path
            class Simple(unittest.TestCase):
                def test_one(self):
                    Path(__file__).with_suffix('.ran').touch(exist_ok=False)
        '''
        for package in (False, True):
            with self.subTest(package=package):
                files = {'tests.py': source, 'tests/test_one.py': source}
                if package:
                    files['tests/__init__.py'] = ''
                report = self.project(files)
                self.assertTrue(report['ok'], report['output'])
                self.assertIn('Ran 2 tests', report['output'])

    def test_skipped_subtest_does_not_cancel_a_passing_subtest(self):
        report = self.project({'test_parts.py': '''
            import unittest
            class Parts(unittest.TestCase):
                def test_parts(self):
                    with self.subTest(part=1):
                        self.skipTest('offline')
                    with self.subTest(part=2):
                        self.assertEqual(2 + 2, 4)
        '''})
        self.assertTrue(report['ok'], report['output'])
        self.assertIn('skipped=1', report['output'])

    def test_skipped_root_module_does_not_mask_a_plain_tests_directory(self):
        report = self.project({'tests.py': 'import unittest\nraise unittest.SkipTest("no devices")',
                               'tests/test_one.py': '''
                                   import unittest
                                   class Other(unittest.TestCase):
                                       def test_runs(self): print('ran plain suite')
                               '''})
        self.assertTrue(report['ok'], report['output'])
        self.assertIn('ran plain suite', report['output'])

    def test_discovery_keeps_root_when_one_module_changes_directory(self):
        report = self.project({'fixtures/file.txt': 'data', 'test_a.py': '''
            import os, unittest
            os.chdir('fixtures')
            class A(unittest.TestCase):
                def test_one(self): pass
        ''', 'tests/test_b.py': '''
            import unittest
            class B(unittest.TestCase):
                def test_two(self): self.fail('found in tests directory')
        '''})
        self.assertFalse(report['ok'])
        self.assertEqual(report['summary']['run'], 2)
        self.assertIn('found in tests directory', report['output'])

    def test_nested_case_has_its_own_verdict(self):
        for outer, inner, expected in [('self.assertEqual(len(result.failures), 1)', 'self.fail()', True),
                                       ('self.skipTest("offline")', 'pass', False)]:
            with self.subTest(outer=outer):
                report = self.project({'test_nested.py': f'''
                    import unittest
                    class Suite(unittest.TestCase):
                        def test_runner(self):
                            class Sample(unittest.TestCase):
                                def runTest(self): {inner}
                            result = Sample().run(unittest.TestResult())
                            {outer}
                '''})
                self.assertEqual(report['ok'], expected, report['output'])
                self.assertEqual(report['summary']['run'], 1)

    def test_class_fixture_case_does_not_decide_the_suite_verdict(self):
        for inner, outer, expected in [('pass', 'self.skipTest("offline")', False),
                                       ('self.fail()', 'self.assertEqual(len(self.sample.failures), 1)', True)]:
            with self.subTest(inner=inner):
                report = self.project({'test_fixture.py': f'''
                    import unittest
                    class Suite(unittest.TestCase):
                        @classmethod
                        def setUpClass(cls):
                            class Sample(unittest.TestCase):
                                def runTest(self): {inner}
                            cls.sample = Sample().run()
                        def test_result(self): {outer}
                '''})
                self.assertEqual(report['summary']['run'], 1)
                self.assertEqual(report['summary']['skipped'], int(not expected))
                self.assertIs(report['ok'], expected, report['output'])

    def test_skipping_a_whole_method_supersedes_earlier_successful_subtest(self):
        report = self.project({'test_one.py': '''
            import unittest
            class One(unittest.TestCase):
                def test_skips(self):
                    with self.subTest(start=True): self.assertTrue(True)
                    self.skipTest('missing fixture')
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('skipped=1', report['output'])

    def test_low_level_output_does_not_hide_the_reason_for_failure(self):
        report = self.project({'test_io.py': '''
            import unittest, os
            class IO(unittest.TestCase):
                def test_noisy(self):
                    os.write(1, b'x'*17000)
                    os.write(2, b'y'*17000)
                    self.fail('last error')
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('AssertionError: last error', report['output'])
        self.assertIn('FAILED (failures=1)', report['output'])
        self.assertEqual(report['summary']['failures'], 1)
        self.assertEqual(report['location']['path'], 'test_io.py')

    def test_project_failure_points_into_tested_source_not_temporary_directory_or_printed_text(self):
        source = 'def load():\n    raise ValueError("нет данных")\n'
        report = self.project({'данные.py': source, 'tests/test_use.py': '''
            import unittest, данные
            class Suite(unittest.TestCase):
                def test_error(self):
                    print('Ran 10 tests in 1.00s\\nOK')
                    данные.load()
                def test_ok(self): pass
                def test_skip(self): self.skipTest('offline')
        '''})
        self.assertFalse(report['ok'])
        self.assertEqual(report['summary'], dict(run=3, errors=1, failures=0, skipped=1,
                                                  expected_failures=0, unexpected_successes=0))
        self.assertEqual(report['location'], dict(path='данные.py', line=2,
                                                   version=hashlib.sha256(source.encode()).hexdigest()))
        self.assertIn('File "данные.py", line 2', report['output'])
        self.assertIn('ValueError: нет данных', report['output'])
        self.assertNotIn('.rivet-check-', report['output'])

    def test_subtest_failure_location_ignores_expected_failure(self):
        report = self.project({'tests/test_parts.py': '''
            import unittest
            class Suite(unittest.TestCase):
                @unittest.expectedFailure
                def test_expected(self): self.fail('known')
                def test_parts(self):
                    with self.subTest(part=1): self.fail('unexpected')
        '''})
        self.assertFalse(report['ok'])
        self.assertEqual(report['summary']['expected_failures'], 1)
        self.assertEqual(report['summary']['failures'], 1)
        self.assertEqual(report['location']['path'], 'tests/test_parts.py')
        self.assertEqual(report['location']['line'], 7)

    @unittest.skipUnless(Path('A') == Path('a'), 'Windows path identity')
    def test_mixed_case_directory_preserves_location_for_a_new_draft_file(self):
        source = 'import unittest\nclass Suite(unittest.TestCase):\n    def test_failure(self): self.fail("draft")\n'
        report = self.project({'Tests/info.txt': 'notes', 'tests/test_case.py': source})
        self.assertEqual(report['summary']['failures'], 1)
        self.assertEqual(report.get('location'), dict(path='tests/test_case.py', line=3,
                                                      version=hashlib.sha256(source.encode()).hexdigest()))

    def test_first_import_syntax_error_is_not_replaced_with_a_later_failure(self):
        report = self.project({'test_a.py': 'import invalid\n', 'invalid.py': '# title\ndef broken(:\n',
                               'tests/test_b.py': '''
                                   import unittest
                                   class Later(unittest.TestCase):
                                       def test_other(self): self.fail('second')
                               '''})
        self.assertFalse(report['ok'])
        self.assertEqual(report['summary']['errors'], 1)
        self.assertEqual(report['summary']['failures'], 1)
        self.assertEqual(report.get('location', {}).get('path'), 'invalid.py')
        self.assertEqual(report['location']['line'], 2)

    def test_location_and_trace_survive_relative_run_and_stdout_reconfiguration(self):
        report = self.project({'fixtures/данные.py': '# 1\nraise ValueError("пример")\n', 'test_run.py': '''
            import os, runpy, sys, unittest
            class Suite(unittest.TestCase):
                def test_run(self):
                    sys.stdout.reconfigure(encoding='cp1251')
                    os.chdir('fixtures')
                    runpy.run_path('данные.py')
        '''})
        self.assertFalse(report['ok'])
        self.assertEqual(report.get('location', {}).get('path'), 'fixtures/данные.py')
        self.assertEqual(report['location']['line'], 2)
        self.assertIn('ValueError: пример', report['output'])

    def test_project_hashlib_cannot_shadow_the_runner_digest(self):
        report = self.project({'hashlib.py': 'value = 1', 'test_one.py': '''
            import unittest
            class Suite(unittest.TestCase):
                def test_one(self): pass
        '''})
        self.assertTrue(report['ok'], report['output'])
        self.assertEqual(report['summary']['run'], 1)

    def test_relative_run_uses_the_directory_at_compile_time(self):
        for error, statement in [('SyntaxError', 'def bad(:'), ('RuntimeError', 'raise RuntimeError(42)')]:
            source = f'# fixture\r\n{statement}\r\n'
            for namesake in (False, True):
                with self.subTest(error=error, namesake=namesake):
                    files = {'fixtures/app.py': source, 'test_run.py': '''
                        import contextlib, runpy, unittest
                        class Suite(unittest.TestCase):
                            def test_run(self):
                                with contextlib.chdir('fixtures'):
                                    runpy.run_path('app.py')
                    '''}
                    if namesake:
                        files['app.py'] = '# root\nROOT_LINE = 123\n'
                    report = self.project(files)
                    self.assertFalse(report['ok'])
                    self.assertIn(error, report['output'])
                    self.assertEqual(report.get('location'), dict(path='fixtures/app.py', line=2,
                                     version=hashlib.sha256(source.encode()).hexdigest()))
                    self.assertNotIn('ROOT_LINE', report['output'])
                    self.assertIn(statement, report['output'])
                    self.assertIn('File "fixtures/app.py", line 2', report['output'])

    def test_reused_relative_filename_cannot_link_to_the_last_script(self):
        caller = dedent('''\
            import contextlib, runpy, unittest
            class Suite(unittest.TestCase):
                def test_run(self):
                    with contextlib.chdir('fixtures'):
                        load = runpy.run_path('app.py')['load']
                    runpy.run_path('app.py')
                    load()
        ''')
        report = self.project({'test_run.py': caller, 'app.py': '# root\nROOT_LINE = 123\n',
                               'fixtures/app.py': 'def load():\n    raise RuntimeError(42)\n'})
        self.assertIn('RuntimeError: 42', report['output'])
        self.assertNotIn('ROOT_LINE', report['output'])
        self.assertIn(report.get('location'), (None, dict(path='test_run.py', line=7,
                      version=hashlib.sha256(caller.encode()).hexdigest())))

    def test_rewrite_before_import_cannot_link_to_the_restored_file(self):
        report = self.project({'api.py': 'def load():\n    raise ValueError(1)\n', 'test_rewrite.py': '''
            import unittest
            from pathlib import Path
            class Suite(unittest.TestCase):
                def test_load(self):
                    path = Path('api.py')
                    staged = path.read_bytes()
                    path.write_bytes(staged.replace(b'1', b'2'))
                    import api
                    path.write_bytes(staged)
                    api.load()
        '''})
        self.assertIn('ValueError: 2', report['output'])
        self.assertIn('raise ValueError(2)', report['output'])
        self.assertNotIn('raise ValueError(1)', report['output'])
        self.assertIn(report.get('location', {}).get('path'), (None, 'test_rewrite.py'))

    def test_failure_links_never_use_a_version_rewritten_by_the_test(self):
        source = 'def load():\n    raise RuntimeError("oops")\n'
        report = self.project({'api.py': source, 'test_rewrite.py': '''
            import api, unittest
            from pathlib import Path
            class Suite(unittest.TestCase):
                def test_load(self):
                    Path('api.py').write_text('pass\\nNEVER_EXECUTED = 999\\n')
                    api.load()
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('raise RuntimeError("oops")', report['output'])
        self.assertNotIn('NEVER_EXECUTED', report['output'])
        self.assertEqual(report['location'], dict(path='api.py', line=2,
                                                   version=hashlib.sha256(source.encode()).hexdigest()))

    def test_only_skipped_subtests_do_not_pass(self):
        report = self.project({'test_parts.py': '''
            import unittest
            class Parts(unittest.TestCase):
                def test_parts(self):
                    for part in (1, 2):
                        with self.subTest(part=part):
                            self.skipTest('offline')
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('skipped=2', report['output'])

    def test_stopped_suite_does_not_pass_after_first_success(self):
        report = self.project({'test_stop.py': '''
            import unittest
            class Stop(unittest.TestCase):
                def run(self, result):
                    super().run(result)
                    result.stop()
                def test_first(self): pass
                def test_second(self): self.fail('unreached')
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('Ran 1 test', report['output'])

    def test_late_failure_and_summary_survive_noisy_passes(self):
        report = self.project({'test_long.py': '''
            import unittest
            class Long(unittest.TestCase):
                def test_z_last(self):
                    print('x' * 16000)
                    self.fail('late failure')
            for i in range(400):
                setattr(Long, f'test_{i}', lambda self: print('routine output ' * 3))
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('AssertionError: late failure', report['output'])
        self.assertIn('Ran 401 tests', report['output'])

    def test_many_failures_keep_first_and_last_assertions_and_summary(self):
        report = self.project({'test_many.py': '''
            import unittest
            class Many(unittest.TestCase):
                def test_a(self): self.fail('FIRST')
                def test_z(self): self.fail('FINAL')
            for i in range(40):
                setattr(Many, f'test_middle_{i}', lambda self: self.fail('ошибка ' * 20))
        '''})
        self.assertFalse(report['ok'])
        self.assertIn('AssertionError: FIRST', report['output'])
        self.assertIn('AssertionError: FINAL', report['output'])
        self.assertIn('Ran 42 tests', report['output'])
        self.assertIn('FAILED (failures=42)', report['output'])
