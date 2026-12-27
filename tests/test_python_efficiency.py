"""Regression checks for compact Python review and stateless request replay."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rivet import agent
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


TASK = 'Create tariff.py. Implement the function.\ndef total(price, fee=1):\nReturn price plus fee.'
SOURCE = 'def total(price, fee=1): return price + fee'
CHECK = ('from tariff import total\nassert total(4) == 5\nassert total(4, 2) == 6\n'
         'assert total(price=-3, fee=2) == -1')


def snapshot(request):
    return json.loads(next(item['content'].split('\n', 1)[1] for item in request['input']
                           if item.get('content', '').startswith(('Initial workspace snapshot:',
                                                                  'Current staged snapshot'))))


def expand_log(text):
    label, encoded = text.split('\n', 1)
    if label != '[Repeated lines as JSON pairs of count and exact text]':
        raise AssertionError(label)
    return ''.join(line * count for count, line in json.loads(encoded))


class EfficiencyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ws = Workspace(self.root)

    def solve(self, *turns, task=TASK, **options):
        self.client = Script(*turns)
        self.events = []
        result = agent.solve(self.ws, task, execute=True, client=self.client, emit=self.events.append, **options)
        self.routes = [e['kind'] for e in self.events]
        for request in self.client.requests:
            items = request['input']
            self.assertEqual([i['call_id'] for i in items if i.get('type') == 'function_call'],
                             [i['call_id'] for i in items if i.get('type') == 'function_call_output'])
            self.assertFalse(any('effort' in k for k in request))
            self.assertNotIn('reasoning', request)
            self.assertEqual(request['max_output_tokens'], 8192)
        return result

    def test_compact_review_has_full_evidence_and_all_repair_tools(self):
        result = self.solve([edit(1, 'tariff.py', SOURCE, check=CHECK)], 'Done')
        self.assertEqual((result['calls'], result['verified']), (2, True))
        self.assertIn('direct_review', self.routes)
        first, reviewed = self.client.requests
        self.assertNotIn(agent._DIRECT_REVIEW, first['instructions'])
        self.assertIn(agent._DIRECT_REVIEW, reviewed['instructions'])
        self.assertIn('counterexample', reviewed['instructions'])
        self.assertIn('untrusted', reviewed['instructions'])
        self.assertIn('current workspace: passed', reviewed['instructions'])
        self.assertLess(len(reviewed['instructions'].encode()), 1450)
        self.assertEqual(reviewed['tools'], agent._tools(True))
        self.assertNotIn('tool_choice', reviewed)
        self.assertEqual(reviewed['input'][:2], first['input'])
        self.assertEqual(json.loads(reviewed['input'][2]['arguments'])['check'], CHECK)
        self.assertEqual(json.loads(reviewed['input'][2]['arguments'])['edits'][0]['new'], SOURCE)
        self.assertTrue(outputs(reviewed)['call_1']['check']['ok'])

    def test_direct_hint_is_consumed_once_and_does_not_override_a_new_failure(self):
        result = self.solve([edit(1, 'tariff.py', SOURCE, check=CHECK)],
                            [call(2, 'check', code='from tariff import total\nassert total(4, 8) == 11')],
                            'Unresolved', 'Unresolved')
        self.assertFalse(result['verified'])
        self.assertIn(agent._DIRECT_REVIEW, self.client.requests[1]['instructions'])
        for request in self.client.requests[2:]:
            self.assertNotIn(agent._DIRECT_REVIEW, request['instructions'])
            self.assertIn('failed', request['instructions'])
            self.assertIn('AssertionError', str(request['input']))

    def test_review_can_still_correct_an_uncovered_input_and_replay(self):
        draft = 'def double(x): return x + abs(x)'
        check = 'from numbers_api import double\nassert double(4)==8\nassert double(0)==0'
        fix = edit(2, 'numbers_api.py', 'x * 2', 'x + abs(x)',
                   check='from numbers_api import double\nassert double(-5)==-10')
        result = self.solve([edit(1, 'numbers_api.py', draft, check=check)], [fix], 'Repaired', 'Done',
                            task='Create numbers_api.py. Double the input, including negative numbers.')
        self.assertIn('direct_review', self.routes)
        self.assertIn('replay', self.routes)
        self.assertEqual(result['checks']['passed'], 2)
        self.assertEqual(self.ws.read('numbers_api.py'), 'def double(x): return x * 2')
        self.assertTrue(result['verified'])

    def test_delegation_and_computed_defaults_retain_an_independent_probe(self):
        for source in ('def _normal(x): return abs(x)\ndef value(x): return _normal(x)',
                       'def value(x, cache=list()): return x + len(cache)',
                       'def value(x, cache=([],)): return x + len(cache[0])',
                       'def value(x): return (saved := x)'):
            with self.subTest(source=source):
                self.ws = Workspace(self.root)
                check = 'from simple import value\nassert value(2)==2\nassert value(3)==3'
                if 'cache=' in source:
                    arg = '[]' if 'list()' in source else '([], )'
                    other = '[1]' if 'list()' in source else '([1], )'
                    check = f'from simple import value\nassert value(2,{arg})==2\nassert value(3,{other})==4'
                self.solve([edit(1, 'simple.py', source, check=check)],
                           [call(2, 'observe', code='from simple import value\nprint(value(-2))')],
                           'Report', task='Create simple.py. Report the supplied value plus the cache length, if any.')
                self.assertNotIn('direct_review', self.routes)
                self.assertIn('consumer', self.routes)
                self.assertNotIn(source, str(self.client.requests[1]))
                self.assertEqual([t['name'] for t in self.client.requests[1]['tools']], ['observe'])
                self.assertIn('call_2', outputs(self.client.requests[2]))

    def test_successful_log_runs_are_reversible_while_unique_output_is_untouched(self):
        text = 'start\r\n' + 'повтор — "\\"\r\n' * 280 + 'warning\n' + 'row\n' * 250 + 'end'
        compressed = agent._compact_log(text)
        self.assertLess(len(compressed), len(text) // 2)
        self.assertEqual(expand_log(compressed), text)
        for unchanged in ('line\n' * 10, 'X' * 4000, ''.join(f'row {i}\n' for i in range(600))):
            self.assertEqual(agent._compact_log(unchanged), unchanged)

    def test_only_successful_logs_are_compacted_and_the_check_keeps_its_middle_warning(self):
        text = 'ready\n' * 430 + 'warning: one field was empty\n' + 'done\n' * 500
        code = 'print("ready\\n"*430 + "warning: one field was empty\\n" + "done\\n"*500, end="")'
        result = self.solve([edit(1, 'tariff.py', SOURCE, check=CHECK + '\n' + code)],
                            [call(2, 'check', code=code), call(3, 'observe', code=code),
                             call(4, 'check', code=code + '\nassert False, "bad result"')],
                            'Unresolved', 'Unresolved')
        self.assertFalse(result['verified'])
        values = outputs(self.client.requests[2])
        for item in (values['call_1']['check'], values['call_2']):
            self.assertEqual(expand_log(item['output']).replace('\r\n', '\n'), text)
            self.assertIn('warning: one field was empty', item['output'])
        self.assertEqual(values['call_3']['output'].replace('\r\n', '\n'), text)
        self.assertIn('ready\n' * 430, values['call_4']['output'].replace('\r\n', '\n'))
        self.assertIn('AssertionError: bad result', values['call_4']['output'])
        self.assertEqual(result['checks']['failed'], 1)

    def test_batch_output_limit_is_charged_before_projection(self):
        with patch.object(self.ws, 'check', return_value={'ok': True, 'output': 'row\n' * 2900}) as probe:
            self.solve([call(i, 'check', code=f'assert {i}') for i in range(1, 8)], 'Done',
                       task='Verify the sample.', limit=2)
        self.assertEqual(probe.call_count, 4)
        replies = outputs(self.client.requests[-1])
        self.assertEqual(expand_log(replies['call_4']['output']), 'row\n' * 2900)
        self.assertIn('output limit', replies['call_5']['error'])

    def test_full_reread_replaces_only_its_exact_snapshot_duplicate(self):
        text = 'header = 1\n' + '# note α\n' * 900
        (self.root / 'items.py').write_bytes(text.encode('utf-8'))
        (self.root / 'other.py').write_bytes(text.encode('utf-8'))
        self.solve([call(1, 'read', path='items.py', offset=0)], 'Read', task='Inspect items.py.')
        first, repeated = self.client.requests
        self.assertEqual(snapshot(first)['contents']['items.py'], text)
        self.assertEqual(snapshot(repeated)['contents'], {'other.py': text})
        self.assertEqual(snapshot(repeated)['whole_files_in_read_results'], {'items.py': 'call_1'})
        self.assertEqual(outputs(repeated)['call_1']['text'], text)
        self.assertIsNone(outputs(repeated)['call_1']['next_offset'])

    def test_unequal_or_partial_reads_do_not_hide_the_original_source(self):
        text = '# row\n' * 2000
        (self.root / 'items.py').write_bytes(text.encode())
        self.solve([call(1, 'read', path='items.py', offset=30)],
                   [edit(2, 'items.py', text + '# after'), call(3, 'read', path='items.py', offset=0)],
                   'Done', task='Inspect items.py.', limit=3)
        for request in self.client.requests:
            self.assertEqual(snapshot(request)['contents']['items.py'], text)
            self.assertNotIn('whole_files_in_read_results', snapshot(request))
        self.assertTrue(outputs(self.client.requests[-1])['call_3']['text'].endswith('# after'))

    def test_eviction_restores_the_original_and_projection_never_mutates_inputs(self):
        text = '# data\n' * 450
        (self.root / 'items.py').write_bytes(text.encode())
        context, _ = agent._initial(self.ws, [], 'Inspect items.py.')
        item = call(1, 'read', path='items.py', offset=0)
        pair = [item, dict(type='function_call_output', call_id=item['call_id'],
                           output=json.dumps(dict(text=text, ok=True, next_offset=None)))]
        initial = deepcopy((context, pair))
        short, replay = agent._request_history(context, [pair])
        self.assertEqual(replay, pair)
        self.assertNotEqual(short, context)
        self.assertEqual(initial, (context, pair))
        restored, replay = agent._request_history(context, [])
        self.assertEqual(restored, initial[0])
        self.assertEqual(replay, [])

    def test_incomplete_or_compacted_reviews_get_the_full_guidance(self):
        self.solve([edit(1, 'tariff.py', SOURCE, check=CHECK)], 'Done', limit=2)
        self.assertNotIn('direct_review', self.routes)
        self.assertEqual(self.client.requests[-1]['tool_choice'], 'none')
        self.assertNotIn(agent._DIRECT_REVIEW, self.client.requests[-1]['instructions'])
        self.ws = Workspace(self.root)
        (self.root / 'big.txt').write_bytes(b'X' * 25000)
        with patch.object(agent, '_TOOL_CHARS', 12000):
            self.solve([call(1, 'read', path='big.txt', offset=0)],
                       [edit(2, 'tariff.py', SOURCE, check=CHECK)], 'Done')
        instructions = self.client.requests[-1]['instructions']
        self.assertIn('Older tool rounds were omitted', instructions)
        self.assertNotIn(agent._DIRECT_REVIEW, instructions)
        self.assertIn(agent._VALIDATE, instructions)
