"""Synthetic black-box calls, without a provider or benchmark data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import evidence
from rivet.agent import _requested_api, solve
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


def proposal(*pairs):
    return [call(2, 'examples', reason='Contrast two readings of the requested public behavior.',
                 cases=[dict(call=expr, expected=expected) for expr, expected in pairs])]


class IndependentReview(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def review(self, task, draft, check, probe, *more, limit=6, seconds=240, execute=True):
        self.ws = Workspace(self.root)
        events = []
        first = edit(1, 'local_api.py', draft, **({'check': check} if execute else {}))
        self.client = Script([first], probe, *more, 'Done', 'Done')
        with patch.object(self.ws, 'check', wraps=self.ws.check) as process:
            result = solve(self.ws, 'Create local_api.py. Implement this function.\n' + task, client=self.client, execute=execute,
                           emit=events.append, limit=limit, seconds=seconds)
            self.probes = process.call_count
        self.routes = [e['kind'] for e in events]
        self.assertLessEqual(result['calls'], limit)
        self.assertFalse((self.root / 'local_api.py').exists())
        return result

    def test_typed_predicate_equality_does_not_prove_a_boolean_return(self):
        task = 'def present(n: int) -> bool:\nReturn a bool indicating whether n is positive.'
        draft = 'def present(n: int) -> bool: return int(n > 0)'
        check = 'from local_api import present\nassert present(6)==True\nassert present(-2)==False'
        result = self.review(task, draft, check, proposal(('present(9)', 'True'), ('present(0)', 'False')))
        self.assertEqual((result['calls'], result['verified'], self.probes), (3, True, 2))
        self.assertEqual(result['independent_examples']['passed'], 0)
        self.assertEqual(result['independent_examples']['mismatches'][0]['actual'], '1')
        caller, reviewer = self.client.requests[1:]
        self.assertEqual([t['name'] for t in caller['tools']], ['examples'])
        self.assertNotIn('int(n > 0)', str(caller))
        self.assertNotIn('present(6)', str(caller))
        self.assertIn('independent_examples', str(reviewer['input']))
        self.assertIn('type', caller['instructions'])
        self.assertEqual(self.ws.read('local_api.py'), draft)

    def test_matching_public_example_does_not_settle_position_vs_value(self):
        task = 'def first(rows):\nReturn the position of the smallest element.\nfirst([0, 4]) -> 0'
        draft = 'def first(rows): return min(rows)'
        check = 'from local_api import first\nassert first([0,3])==0\nassert first([8,1])==1'
        result = self.review(task, draft, check, proposal(('first([17, 8, 12])', '1')))
        self.assertEqual((result['public_examples']['passed'], result['independent_examples']['passed']), (1, 0))
        self.assertIn('position', self.client.requests[1]['instructions'])
        self.assertEqual(result['independent_examples']['mismatches'][0]['actual'], '8')
        self.assertEqual(self.routes.count('consumer'), 1)
        self.assertTrue(result['verified'])

    def test_groups_and_order_need_discriminating_inputs(self):
        pairs = [('Keep groups in the supplied order.', 'sorted(rows)', '[[17, 3], [8], [17, 3]]'),
                 ('Flatten groups in the supplied order.', 'rows', '[17, 3, 8, 17, 3]')]
        for rule, expr, expected in pairs:
            with self.subTest(rule=rule):
                task = 'def group(rows) -> list:\n' + rule
                draft = f'def group(rows) -> list: return {expr}'
                check = 'from local_api import group\nassert group([])==[]\nassert group([[]])==[[]]'
                result = self.review(task, draft, check, proposal(('group([[17,3],[8],[17,3]])', expected)))
                self.assertEqual(result['independent_examples']['passed'], 0)
                self.assertEqual((result['calls'], result['checks']['failed']), (3, 0))
                self.assertIn('unequal groups', self.client.requests[1]['instructions'])

    def test_omission_override_omission_and_changed_earlier_results(self):
        task = 'def pack(item, prefix=0):\nReturn an independent new list of prefix and item on each call.'
        draft = ('_buf=[]\n_previous=0\ndef pack(item, prefix=0):\n    global _previous\n'
                 '    _previous = prefix or _previous\n    _buf[:] = [_previous, item]\n    return _buf')
        check = 'from local_api import pack\nassert pack(6)==[0,6]'
        probe = proposal(('pack(7)', '[0, 7]'), ('pack(7, 8)', '[8, 7]'), ('pack(7)', '[0, 7]'))
        fixed = 'def pack(item, prefix=0): return [prefix, item]'
        repaired = 'from local_api import pack\na=pack(7)\nassert pack(7,8)==[8,7]\nassert pack(7)==a==[0,7]'
        result = self.review(task, draft, check, probe, [edit(3, 'local_api.py', fixed, draft, check=repaired)])
        before = outputs(self.client.requests[2])['call_2']
        self.assertEqual((before['passed'], before['total']), (2, 3))
        self.assertEqual(before['observations'][0]['result_after_calls'], '[8, 7]')
        self.assertEqual(before['observations'][0]['case'], 1)
        self.assertEqual(result['independent_examples'], {'passed': 3, 'total': 3, 'mismatches': []})
        self.assertEqual((result['calls'], result['checks']['passed'], self.probes), (4, 2, 5))
        self.assertEqual(self.routes.count('consumer'), 1)
        self.assertTrue(result['verified'])

    def test_restoring_the_first_result_does_not_hide_a_transient_change(self):
        task = 'def pack(item):\nReturn a fresh list for each item.'
        draft = '_buf = []\ndef pack(item):\n    _buf[:] = [item]\n    return _buf'
        check = 'from local_api import pack\nassert pack(1)==[1]'
        probe = proposal(('pack(7)', '[7]'), ('pack(8)', '[8]'), ('pack(7)', '[7]'))
        for source in (draft, 'def pack(item): return [item]'):
            with self.subTest(source=source):
                report = self.review(task, source, check, probe)['independent_examples']
                self.assertEqual((report['passed'], report['total']), (3, 3))
                changed = [(row['case'], row['result_after_calls']) for row in report.get('observations', [])]
                self.assertEqual(changed, [(1, '[8]'), (2, '[7]')] if source == draft else [])

    def test_argument_mutation_is_evidence_only_and_can_be_required(self):
        for rule, matched in [('Sort the list in place.', 1), ('Return sorted rows.', 1),
                              ('Sort the rows. Do not mutate the input.', 0)]:
            with self.subTest(rule=rule):
                task = 'def arrange(rows):\n' + rule
                draft = 'def arrange(rows):\n    rows.sort()\n    return rows'
                check = 'from local_api import arrange\nassert arrange([1,2])==[1,2]'
                result = self.review(task, draft, check, proposal(('arrange(rows=[8, 2])', '[2, 8]')))
                report = result['independent_examples']
                self.assertEqual(report['passed'], matched)
                note, = report['observations']
                self.assertEqual(note['inputs_after_call'], "((), {'rows': [2, 8]})")
                self.assertEqual(note['call'], 'arrange(rows=[8, 2])')
                self.assertEqual((result['verified'], result['checks']['failed']), (True, 0))
                self.assertEqual(self.ws.read('local_api.py'), draft)

    def test_same_value_different_type_or_dictionary_order_is_advisory(self):
        for want, actual in [('2', '2.0'), ("{'zz': 3, 'aa': 4}", "{'aa': 4, 'zz': 3}"),
                             ('[2, 3]', '[2.0, 3]')]:
            with self.subTest(want=want):
                task = 'def give(x):\nReturn the associated data.'
                draft = f'def give(x): return {actual}'
                check = f'from local_api import give\nassert give(8)=={want}'
                result = self.review(task, draft, check, proposal(('give(5)', want)))
                report = result['independent_examples']
                self.assertEqual((report['passed'], report['mismatches']), (1, []))
                self.assertEqual(report['observations'][0]['same_value_other_type_or_order'], actual)
                self.assertEqual(result['verification'], 'passed')

    def test_user_examples_keep_isolated_modules_and_their_own_verdict(self):
        task = 'def tally(x) -> int:\nReturn x on every call.\ntally(4) -> 4\ntally(8) -> 8'
        draft = 'seen = 0\ndef tally(x) -> int:\n    global seen\n    seen += 1\n    return x + seen - 1'
        check = 'from local_api import tally\nassert tally(4)==4'
        result = self.review(task, draft, check, proposal(('tally(11)', '11'), ('tally(19)', '19')))
        self.assertEqual((result['public_examples']['passed'], result['independent_examples']['passed']), (2, 1))
        self.assertNotIn('observations', result['public_examples'])
        self.assertTrue(result['verified'])

    def test_lazy_result_keeps_an_independent_observe_call(self):
        task = 'def walk(rows) -> Iterator[int]:\nYield the elements in supplied order.'
        draft = 'from typing import Iterator\ndef walk(rows) -> Iterator[int]: return iter(rows)'
        check = 'from local_api import walk\nassert list(walk([3]))==[3]'
        probe = [call(2, 'observe', code='from local_api import walk\nprint(list(walk([8,3,8])))')]
        result = self.review(task, draft, check, probe)
        self.assertEqual([t['name'] for t in self.client.requests[1]['tools']], ['observe'])
        self.assertIn('[8, 3, 8]', outputs(self.client.requests[2])['call_2']['output'])
        self.assertEqual((result['calls'], result['checks']['passed']), (3, 1))
        self.assertNotIn('independent_examples', result)

    def test_large_single_declaration_uses_advisory_examples_without_persistent_assertions(self):
        task = 'def choose(x):\nReturn the selected item.'
        draft = '# synthetic filler\n' * 65 + 'def choose(x): return x[-1]'
        check = 'from local_api import choose\nassert choose([5])==5'
        result = self.review(task, draft, check, proposal(('choose([4, 8])', '4')))
        self.assertEqual([tool['name'] for tool in self.client.requests[1]['tools']], ['examples'])
        self.assertNotIn('synthetic filler', str(self.client.requests[1]))
        self.assertEqual((result['checks']['passed'], result['verified'], result['calls']), (1, True, 3))
        self.assertEqual(result['independent_examples']['passed'], 0)

    def test_valid_numeric_shortcut_and_no_probe_when_time_or_execution_excluded(self):
        task = 'def fee(x: int, y=1) -> int:\nReturn x plus y.'
        draft = 'def fee(x: int, y=1) -> int: return x + y'
        check = 'from local_api import fee\nassert fee(5)==6\nassert fee(5,2)==7\nassert fee(4,2)==6'
        result = self.review(task, draft, check, 'Done')
        self.assertEqual((result['calls'], self.probes), (2, 1))
        self.assertIn('direct_review', self.routes)
        for options, suffix in [({'limit': 5}, ''), ({'seconds': 40}, ''), ({'execute': False}, ''),
                                ({}, '\nDo not run tests.'), ({}, '\nНе запускай код.')]:
            with self.subTest(options=options, suffix=suffix):
                result = self.review(task + suffix, draft, None, 'Done', **options)
                self.assertNotIn('consumer', self.routes)
                self.assertNotIn('challenge', self.routes)
                self.assertEqual(self.probes, 0)
                self.assertFalse(result['verified'])

    def test_unknown_calls_and_invalid_reports_do_not_become_evidence(self):
        task = 'def give(x) -> list:\nReturn a new list.'
        draft = 'def give(x) -> list: return [x]'
        for expr in ('other(1)', 'give(other())', 'give(unknown=3)'):
            result = self.review(task, draft, 'import local_api', proposal((expr, '[3]')))
            self.assertNotIn('independent_examples', result)
            self.assertEqual(self.probes, 1)
        request = 'Create local_api.py. Implement this function.\n' + task
        subject = evidence.target(request, _requested_api(Workspace(self.root), request))
        cases = evidence.predictions(subject, [{'call':'give(4)', 'expected':'[4]'}])
        for notes in ([], [{'made_up': 'abc'}], [{'result_after_calls': 'X' * 97}], [None]):
            with self.subTest(notes=notes):
                data = json.dumps(dict(results=[None], notes=notes))
                with patch.object(self.ws, 'check', return_value={'ok': True, 'output': '\nexamples=' + data}):
                    self.assertIn('error', cases.run(self.ws, 1, observe=True))
