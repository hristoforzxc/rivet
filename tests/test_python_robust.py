"""Exercise verification with real interpreter runs and mutations between model turns."""
import json
from pathlib import Path
import tempfile
import unittest

from rivet import agent
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


BASE = 'from prices import BASE\ndef total(n): return BASE - n\n'
FIX = 'from prices import BASE\ndef total(n): return BASE + n\n'
PROBE = 'from basket import total\nassert total(2) == 13, "CART_CHECK"'
SUITE = ('import unittest\nfrom basket import total\nclass Cart(unittest.TestCase):\n'
         '    def test_total(self): self.assertEqual(total(2), 13)\n')


def scenario(version, name):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ws = version.Workspace(root)
        (root/'basket.py').write_bytes(BASE.encode('utf-8'))
        (root/'prices.py').write_bytes(b'BASE = 11\r\n')
        suite = name.startswith('suite')
        if suite:
            (root/'test_basket.py').write_bytes(SUITE.encode('utf-8'))
        prompt = 'Change basket.total to add the surcharge.'
        prepared = edit(1, 'basket.py', 'BASE + n', 'BASE - n', check=None if suite else PROBE)
        actions = [[prepared]]
        expect = False

        def change(_body):
            if name.endswith('dependency'):
                (root/'prices.py').write_bytes(b'BASE = 90\r\n')
            elif name.endswith('deleted'):
                (root/'prices.py').unlink()
            elif name.endswith('overlay'):
                ws.write('basket.py', BASE)
            elif name.endswith('conflict'):
                (root/'basket.py').write_bytes(b'# a concurrent edit to the tracked source\n')
            elif name.endswith('new_package'):
                (root/'prices').mkdir()
                (root/'prices/__init__.py').write_bytes(b'BASE = 41\n')
            elif name.endswith('hidden'):
                (root/'.private').write_bytes(b'changed')
            elif name.endswith('same_bytes'):
                (root/'prices.py').write_bytes(b'BASE = 11\r\n')
            elif name.endswith('new_test'):
                (root/'test_more.py').write_bytes(SUITE.replace('13)', '14)').encode('utf-8'))
            elif name.endswith('restore'):
                (root/'prices.py').write_bytes(b'BASE = 88\r\n')
                (root/'prices.py').write_bytes(b'BASE = 11\r\n')
            elif name.endswith('mixed') or name.endswith('retested'):
                (root/'prices.py').write_bytes(b'BASE = 90\r\n')
                return [call(2, 'check', code=PROBE if name.endswith('retested') else 'import basket')]
            elif name.endswith('mixed_good'):
                (root/'prices.py').write_bytes(b'BASE = 11 # reorganized\r\n')
                return [call(2, 'check', code='import basket')]
            return 'Done'

        if name in ('missing_py', 'missing_header', 'missing_declared', 'missing_text', 'unrelated_edit', 'read_only'):
            prompt = {
                'missing_py': 'Create forecast.py with a price constant.',
                'missing_header': 'Create forecast.py.\ndef total(n: int) -> int:\nReturn the total.',
                'missing_declared': 'Create forecast.py. Implement the function.\ndef total(n: int) -> int:\nReturn the total.',
                'missing_text': 'Create forecast.txt with the result.',
                'unrelated_edit': 'Create forecast.py with a price constant.',
                'read_only': 'Create forecast.py. Do not edit any files. Explain only.',
            }[name]
            actions = [[call(1, 'check', code='import basket')]] if name != 'unrelated_edit' else [[prepared]]
        elif name in ('empty_patch', 'no_patch_requested', 'reverted_patch'):
            expect = name != 'no_patch_requested'
            actions = [[call(1, 'check', code='import basket')]]
            if name == 'reverted_patch':
                actions = [[edit(1, 'basket.py', FIX), edit(2, 'basket.py', BASE, check='import basket')]]
        elif name in ('actual_patch', 'existing_draft'):
            expect = True
            if name == 'existing_draft':
                ws.write('preexisting.md', 'unrelated')
                actions = [[call(1, 'check', code='import basket')]]
        elif name in ('syntax_draft', 'syntax_existing', 'syntax_fixed', 'syntax_bom'):
            if name == 'syntax_existing':
                (root/'damaged.py').write_bytes(b'def broken(: pass\n')
            elif name == 'syntax_bom':
                actions = [[edit(1, 'basket.py', '\ufeff' + FIX, check=PROBE)]]
            else:
                actions = [[edit(1, 'basket.py', 'def total(n: return n', check='from prices import BASE\nassert BASE == 11')]]
                if name == 'syntax_fixed':
                    actions.append([edit(2, 'basket.py', FIX, check=PROBE)])
        elif name.startswith('discover_'):
            text = 'import unittest\nclass T(unittest.TestCase):\n    def test_run(self): pass\n'
            if name == 'discover_fixture_error':
                text += '    @classmethod\n    def tearDownClass(cls): raise ValueError("teardown failed")\n'
            if name == 'discover_no_tests':
                text = 'import unittest\nclass T(unittest.TestCase): pass\n'
            if name == 'discover_never_run':
                text = text.replace('test_run(self): pass','test_run(self): self.fail("unexecuted")')
            code = text + 's = unittest.defaultTestLoader.loadTestsFromTestCase(T)\n'
            if name == 'discover_assertion':
                code += 'assert s.countTestCases() == 1\n'
            elif name == 'discover_called':
                code = 'def test_price():\n    assert 2 + 8 == 10\ntest_price()\n'
            elif name == 'discover_function':
                code = 'def test_price():\n    assert 2 + 8 == 1\n'
            elif name == 'discover_nested':
                code = ('import unittest\nclass Outer(unittest.TestCase):\n'
                        '    def test_runner(self):\n'
                        '        result = unittest.TestResult()\n'
                        '        unittest.TestSuite().run(result)\n'
                        '        self.assertEqual(result.testsRun, 0)\nOuter("test_runner").run()\n')
            elif name == 'discover_reused':
                code += 'r = unittest.TestResult()\ns.run(r)\nunittest.TestSuite().run(r)\n'
            elif name == 'discover_bare_suite':
                code += 'unittest.BaseTestSuite().run(unittest.TestResult())\n'
            elif name != 'discover_never_run':
                code += 's.run(unittest.TestResult())\n'
            actions = [[call(1, 'check', code=code)]]
        elif name == 'compacted_failure':
            (root/'large.md').write_bytes(b'notes\n' * 3500)
            actions = [[call(1, 'check', code=PROBE)]] + [[call(n,'read',path='large.md')] for n in range(2,9)]
        elif name == 'compacted_regression':
            (root/'large.md').write_bytes(b'notes\n' * 3500)
            first = 'from basket import total\nassert total(5) == 6, "ORIGINAL_RATE_WAS_SIX"'
            actions = [[call(1, 'check', code=first)], [prepared]] + [[call(n,'read',path='large.md')] for n in range(3,10)]
        actions.append(change)
        if name.endswith(('mixed','mixed_good','retested')):
            actions.append('Done')
        client = Script(*actions)
        result = version.solve(ws, prompt, client=client, execute=True, suite=suite, expect_edits=expect,
                               limit=len(actions), seconds=65)
        extra = {'calls': len(client.requests), 'verified': result['verified'], 'status': result['verification']}
        if result.get('checks'):
            extra['checks'] = {k: v for k,v in result['checks'].items() if k != 'items'}
        if 'suite' in result:
            extra['suite'] = {'ok':result['suite']['ok'], 'stale':result['suite'].get('stale',False)}
        if 'contract_issue' in result:
            extra['contract_issue'] = result['contract_issue']
        if name in ('syntax_draft', 'syntax_fixed'):
            extra['syntax_visible'] = 'Python syntax error in basket.py at line 1' in str(client.requests[1]['input'])
        if name.startswith('compacted'):
            final = client.requests[-1]
            extra['kept_diagnostic'] = ('ORIGINAL_RATE_WAS_SIX' if name.endswith('regression') else 'CART_CHECK') in str(final['input'])
            extra['compact'] = 'Older tool rounds were omitted' in final['instructions']
            extra['paired'] = sorted(outputs(final)) == sorted(i['call_id'] for i in final['input'] if i.get('type') == 'function_call')
            records = [i['content'] for i in final['input'] if i.get('role') == 'user' and
                       i['content'].startswith('Check evidence after context trimming')]
            extra['summary_size'] = sum(map(len, records))
            if records:
                extra['baseline'] = json.loads(records[0].split('\n',1)[1])['failing_probes'][0]['passed_before_edits']
        return extra


STALE = ('dependency', 'deleted', 'new_package', 'overlay', 'conflict', 'suite_dependency', 'suite_new_test')
DELIVERY = ('missing_py', 'missing_header', 'missing_declared', 'missing_text', 'unrelated_edit', 'empty_patch',
            'reverted_patch', 'existing_draft', 'syntax_draft')
FAIL = ('mixed', 'retested', 'discover_fixture_error', 'discover_no_tests', 'discover_reused', 'discover_bare_suite')
NOT_RUN = ('discover_never_run', 'discover_function')
COMPACT = ('compacted_failure', 'compacted_regression')
GOOD = ('same_bytes', 'hidden', 'restore', 'mixed_good', 'suite_hidden', 'suite_same_bytes', 'read_only',
        'no_patch_requested', 'actual_patch', 'syntax_existing', 'syntax_fixed', 'syntax_bom', 'discover_valid',
        'discover_assertion', 'discover_called', 'discover_nested')
EXPECTED = {case: verdict for group, verdict in [(STALE, 'stale'), (DELIVERY + FAIL + COMPACT, 'failed'),
                                                 (NOT_RUN, 'not_run'), (GOOD, 'passed')] for case in group}


class VerificationIntegrity(unittest.TestCase):
    def check_case(self, name):
        row = scenario(agent, name)
        self.assertEqual(row['status'], EXPECTED[name], name)
        self.assertEqual(row['verified'], name in GOOD, name)
        if name in ('syntax_draft', 'syntax_fixed'):
            self.assertTrue(row['syntax_visible'], name)
        return row

    def test_an_external_change_invalidates_the_correct_evidence(self):
        for name in STALE:
            with self.subTest(case=name):
                row = self.check_case(name)
                self.assertEqual(row['calls'], 2)
                if 'suite' in row:
                    self.assertEqual(row['suite'], {'ok': True, 'stale': True})
                else:
                    self.assertEqual((row['checks']['stale'], row['checks']['passed']), (1, 0))

    def test_missing_deliverables_and_invalid_drafts_do_not_cancel_the_actual_test_result(self):
        for name in DELIVERY:
            with self.subTest(case=name):
                row = self.check_case(name)
                self.assertEqual(row['calls'], 2)
                self.assertEqual(row['checks']['passed'], 1)
                self.assertTrue(row['contract_issue'])

    def test_mixed_snapshots_replay_the_old_behavior_and_report_the_regression(self):
        for name in ('mixed', 'retested'):
            with self.subTest(case=name):
                row = self.check_case(name)
                self.assertEqual(row['checks']['regressions'], 1)
                self.assertEqual(row['calls'], 3)

    def test_direct_suites_and_uninvoked_test_declarations(self):
        for name in FAIL + NOT_RUN:
            if name.startswith('discover_'):
                with self.subTest(case=name):
                    self.check_case(name)

    def test_compaction_keeps_a_bounded_diagnostic_and_complete_tool_pairs(self):
        for name in COMPACT:
            with self.subTest(case=name):
                row = self.check_case(name)
                self.assertTrue(row['kept_diagnostic'] and row['compact'] and row['paired'])
                self.assertLess(row['summary_size'], 3100)
                self.assertEqual(row['baseline'], name == 'compacted_regression')

    def test_valid_cases_including_restores_and_nested_checks_are_still_verified(self):
        for name in GOOD:
            with self.subTest(case=name):
                self.check_case(name)

    def test_snapshot_validation_includes_empty_projects_and_does_not_pin_reads(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ws = Workspace(root)
        self.assertTrue(ws.matches_snapshot({}))
        (root/'notes.txt').write_bytes(b'abc')
        self.assertFalse(ws.matches_snapshot({}))
        versions = {}
        self.assertTrue(ws.check('pass', verify=True, versions=versions)['ok'])
        self.assertTrue(ws.matches_snapshot(versions))
        self.assertEqual(ws._seen, {})
