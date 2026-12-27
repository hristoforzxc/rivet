"""End-to-end unittest discovery in disposable, multi-file Python workspaces."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest
from unittest.mock import patch

from rivet.agent import solve
from rivet.preview import run_python, run_tests
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


PASS = '''
    import unittest
    from pathlib import Path
    class Smoke(unittest.TestCase):
        def test_runs(self): Path(__file__).with_suffix('.ran').touch(exist_ok=False)
'''
CONTRACT = '''
    import unittest
    from shop.prices import total as quote
    class Prices(unittest.TestCase):
        def test_coupon(self): self.assertEqual(quote(7, 2), 5)
'''
BROKEN = 'def total(price, coupon):\n    return price + coupon\n'
FIXED = BROKEN.replace('+', '-')


def suite_payload(request):
    report = next(r['content'] for r in request['input']
                  if r.get('content', '').startswith('Current project test suite'))
    return json.loads(report.split('\n', 1)[1])


class ProjectTests(unittest.TestCase):
    def project(self, files):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ws = Workspace(Path(tmp.name))
        for path, text in files.items():
            ws.write(path, dedent(text))
        return ws

    def test_src_package_visible_to_the_suite_check_observation_and_script(self):
        probe = 'from shop.prices import total\nprint(total(7, 2))\nassert total(7, 2) == 5'
        ws = self.project({'src/shop/__init__.py': '', 'src/shop/prices.py': FIXED,
                           'tests/test_prices.py': CONTRACT, 'examples/demo.py': probe})
        client = Script([call(1, 'observe', code=probe), call(2, 'check', code=probe)], 'Done')
        result = solve(ws, 'Verify the project', execute=True, suite=True, client=client, limit=2)
        self.assertTrue(result['suite']['ok'], result['suite']['output'])
        self.assertEqual(result['suite']['summary']['run'], 1)
        self.assertTrue(result['verified'], result)
        for item in [*outputs(client.requests[1]).values(), run_python(ws, 'examples/demo.py')]:
            self.assertTrue(item['ok'], item)
            self.assertIn('5', item['output'])
        self.assertFalse(list(ws.root.iterdir()))

    def test_project_root_and_standard_library_take_priority_over_src(self):
        ws = self.project({'prices.py': 'amount = 5', 'src/prices.py': 'amount = 6',
                           'src/fractions.py': 'raise ValueError("wrong import")', 'test_price.py': '''
                               import unittest, prices, fractions
                               class Test(unittest.TestCase):
                                   def test_root(self): self.assertEqual(prices.amount, fractions.Fraction(5))
                           '''})
        result = run_tests(ws)
        self.assertTrue(result['ok'], result)

    def test_sibling_namespaces_and_packages_are_distinct_and_run_once(self):
        for package in (False, True):
            with self.subTest(package=package):
                files = {'test_math.py': PASS, 'tests/test_math.py': PASS,
                         'tests/unit/store/test_math.py': PASS, 'tests/service/test_math.py': PASS,
                         'tests/service/__init__.py': '', 'tests/unit/store/data.py': 'expected = 5',
                         'tests/unit/store/test_prices.py': CONTRACT.replace('import unittest',
                             'from .data import expected\n    import unittest').replace('2), 5)', '2), expected)'),
                         'shop/__init__.py': '', 'shop/prices.py': BROKEN,
                         'examples/standalone/test_sample.py': 'raise RuntimeError("outside tests")'}
                if package:
                    files['tests/__init__.py'] = ''
                report = run_tests(self.project(files))
                self.assertFalse(report['ok'], report)
                self.assertEqual(report['summary']['run'], 5, report)
                self.assertEqual(report['summary']['failures'], 1, report)
                self.assertEqual(report['summary']['errors'], 0, report)
                self.assertEqual(report['location']['path'], 'tests/unit/store/test_prices.py')
                self.assertIn('AssertionError: 9 != 5', report['output'])

    def test_load_tests_controls_discovery_even_under_a_plain_directory(self):
        files = {'test_smoke.py': PASS, 'tests/units/sample/test_excluded.py': 'raise AssertionError("excluded")',
                 'tests/units/sample/__init__.py': dedent(PASS) + '\ndef load_tests(loader, tests, pattern): return tests\n'}
        result = run_tests(self.project(files))
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['summary']['run'], 2, result)

    def test_nested_failure_cannot_be_verified_by_a_passing_smoke_test(self):
        ws = self.project({'test_smoke.py': PASS, 'tests/unit/test_prices.py': CONTRACT,
                           'shop/__init__.py': '', 'shop/prices.py': BROKEN})
        client = Script([call(1, 'check', code='assert 2+2 == 4')], 'Done')
        result = solve(ws, 'Fix price calculation', execute=True, suite=True, client=client, limit=2)
        self.assertFalse(result['verified'], result)
        self.assertEqual(result['suite']['summary']['run'], 2)
        self.assertEqual(result['suite']['summary']['failures'], 1)
        self.assertEqual(result['checks']['passed'], 1)
        self.assertIn('AssertionError: 9 != 5', client.requests[0]['input'][-2]['content'])

    def test_nested_import_errors_point_to_the_actual_source(self):
        ws = self.project({'test_smoke.py': PASS, 'tests/unit/test_prices.py': CONTRACT,
                           'src/shop/__init__.py': '', 'src/shop/prices.py': '# broken\ndef total(:\n'})
        report = run_tests(ws)
        self.assertFalse(report['ok'], report)
        self.assertEqual(report['summary']['errors'], 1)
        self.assertEqual((report['location']['path'], report['location']['line']), ('src/shop/prices.py', 2))
        self.assertIn('SyntaxError', report['output'])

    def test_suite_remains_opt_in(self):
        ws = self.project({'tests/unit/test_prices.py': CONTRACT, 'src/shop/prices.py': BROKEN})
        with patch.object(ws, 'check', side_effect=AssertionError('unexpected execution')):
            result = solve(ws, 'Explain', client=Script('Read only'), execute=True)
        self.assertNotIn('suite', result)
        self.assertFalse(result['verified'])


    def test_failure_hints_find_reexports_and_point_at_the_actual_body(self):
        header = '# строка\r\n' * 2600
        impl = 'src/shop/engine.py'
        files = {f'a/{i:03}.txt': 'padding' for i in range(40)}
        files.update({'tests/unit/test_prices.py': CONTRACT, 'src/shop/__init__.py': '',
                      'src/shop/prices.py': 'from .engine import total', impl: header + BROKEN,
                      'src/other/engine.py': 'def total(value): return value', 'test_smoke.py': PASS})
        ws = self.project(files)

        def read_from_report(request):
            report = suite_payload(request)
            self.assertEqual(report['location']['path'], 'tests/unit/test_prices.py')
            self.assertEqual(report['related'], [dict(path=impl, line=2601, name='total',
                                                       read_offset=len(header)-1000)])
            self.assertNotIn('return price + coupon', str(request['input']))
            self.assertNotIn('src/other/engine.py', str(request['input']))
            self.assertNotIn(impl, request['instructions'])
            self.assertIn('AssertionError: 9 != 5', report['output'])
            item = report['related'][0]
            return [call(1, 'read', path=item['path'], offset=item['read_offset'])]

        def fix_seen_source(request):
            source = outputs(request)['call_1']['text']
            self.assertIn(BROKEN, source)
            return [edit(2, impl, 'price - coupon', 'price + coupon')]

        client = Script(read_from_report, fix_seen_source, 'Done')
        result = solve(ws, 'Correct the failing test by repairing the implementation.', execute=True,
                       suite=True, client=client, limit=3)
        self.assertTrue(result['verified'], result)
        self.assertEqual(result['suite']['summary']['run'], 2)
        self.assertEqual(set(result['suite']), {'ok', 'summary', 'output'})
        updated = suite_payload(client.requests[-1])
        self.assertTrue(updated['ok'])
        self.assertNotIn('related', updated)
        self.assertNotIn('9 != 5', updated.get('output', ''))
        self.assertFalse(list(ws.root.iterdir()))

    def test_hints_follow_module_aliases_bound_methods_and_previous_assignment(self):
        for setup, statement in [
            ('import shop.prices as p', 'self.assertEqual(\n            p.total(7, 2), 5)'),
            ('from shop.prices import total', 'value = total(7, 2)\n        self.assertEqual(value, 5)'),
            ('from shop.prices import Cart', 'cart = Cart()\n        self.assertEqual(cart.total(7, 2), 5)'),
            ('from shop.prices import Cart', 'quote = Cart().total\n        self.assertEqual(quote(7, 2), 5)'),
        ]:
            with self.subTest(statement=statement):
                test = f'import unittest\n{setup}\nclass Prices(unittest.TestCase):\n    def test_coupon(self):\n        {statement}\n'
                ws = self.project({'shop/__init__.py': '', 'tests/test_prices.py': test,
                                   'shop/prices.py': BROKEN + 'class Cart:\n    def total(self, a, b): return a + b\n'})
                first = {}
                report = run_tests(ws, first_failure=first)
                self.assertEqual(report['summary']['failures'], 1, report)
                line = 4 if 'Cart' in setup else 1
                self.assertEqual(first.get('related'), [dict(path='shop/prices.py', line=line,
                                                               name='total', read_offset=0)], first)

    def test_mismatched_implementation_bytes_do_not_get_an_anchor(self):
        ws = self.project({'shop/__init__.py': '', 'shop/prices.py': FIXED, 'test_prices.py': '''
            from pathlib import Path
            path = Path('shop/prices.py')
            original = path.read_bytes()
            path.write_bytes(original.replace(b'-', b'+'))
            from shop.prices import total
            path.write_bytes(original)
            import unittest
            class Test(unittest.TestCase):
                def test_bad(self): self.assertEqual(total(7, 2), 5)
        '''})
        first = {}
        report = run_tests(ws, first_failure=first)
        self.assertIn('9 != 5', first['output'])
        self.assertEqual(report['location']['path'], 'test_prices.py')
        self.assertNotIn('related', first)

    def test_hint_resolution_never_repeats_a_getter_or_a_call(self):
        ws = self.project({'shop/__init__.py': '', 'shop/prices.py': BROKEN, 'test_prices.py': '''
            import unittest
            from shop.prices import total
            seen = []
            class Cart:
                @property
                def quote(self):
                    seen.append('get')
                    return total
            class Test(unittest.TestCase):
                def test_first(self):
                    cart = Cart()
                    self.assertEqual(cart.quote(7, 2), 5)
                def test_second(self): self.assertEqual(seen, ['get'])
        '''})
        first = {}
        report = run_tests(ws, first_failure=first)
        self.assertEqual(report['summary']['failures'], 1, report)
        self.assertEqual(report['summary']['errors'], 0)
        self.assertNotIn('related', first)

    def test_expected_failures_alone_do_not_verify_broken_code(self):
        known = CONTRACT.replace('    def test_coupon', '    @unittest.expectedFailure\n        def test_coupon')
        ws = self.project({'shop/__init__.py': '', 'shop/prices.py': BROKEN, 'test_known.py': known})
        result = solve(ws, 'Check the project.', client=Script('Report'), execute=True, suite=True, limit=1)
        self.assertEqual(result['suite']['summary']['expected_failures'], 1, result)
        self.assertFalse(result['verified'], result)
        ws.write('test_smoke.py', dedent(PASS))
        report = run_tests(ws)
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['summary']['expected_failures'], 1)
        self.assertEqual(report['summary']['run'], 2)
