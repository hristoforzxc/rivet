"""Resource limits, staged deliverables and evidence across stateless turns."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rivet import agent
from rivet.workspace import Workspace
from test_agent import Script, call, edit, outputs


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ws = Workspace(self.root)

    def solve(self, task, *turns):
        self.client = Script(*turns)
        return agent.solve(self.ws, task, client=self.client, execute=True, limit=len(turns))

    def test_named_module_and_symbol_take_priority_over_unrelated_text(self):
        for path in ('a.txt', 'b.txt'):
            (self.root / path).write_bytes(b'x' * 11000)
        source = 'def compute_fee(): return 1\n' + '# relevant\n' * 500
        (self.root / 'z.py').write_bytes(source.encode())
        for task in ('Update z.py.', 'Update compute_fee().'):
            with self.subTest(task=task):
                context, _ = agent._initial(self.ws, [], task)
                files = json.loads(context[-2]['content'].split('\n', 1)[1])
                self.assertEqual(files['files'], ['a.txt', 'b.txt', 'z.py'])
                self.assertEqual(files['contents']['z.py'], source)
                self.assertLessEqual(sum(map(len, files['contents'].values())), agent._PRELOAD_CHARS)

    def test_repeated_full_reads_keep_one_source_and_survive_eviction(self):
        text = '# text\n' * 1000
        (self.root / 'report.py').write_bytes(text.encode())
        context, _ = agent._initial(self.ws, [], 'Review report.py.')
        turns = [[call(i, 'read', path='report.py', offset=0),
                  dict(type='function_call_output', call_id=f'call_{i}',
                       output=json.dumps(dict(ok=True, text=text, next_offset=None)))] for i in range(1, 5)]
        before = deepcopy((context, turns))
        for start in range(len(turns)):
            request, replay = agent._request_history(context, turns[start:])
            items = outputs(dict(input=replay))
            first = f'call_{start + 1}'
            self.assertEqual(items[first]['text'], text)
            snapshot = json.loads(request[-2]['content'].split('\n', 1)[1])
            self.assertEqual(snapshot['whole_files_in_read_results'], {'report.py': first})
            self.assertEqual(len(replay), 2 * (len(turns) - start))
            for key in items.keys() - {first}:
                self.assertEqual(items[key], dict(ok=True, next_offset=None, whole_file_in_read_result=first))
        self.assertEqual(before, (context, turns))

    def test_partial_or_changed_reads_are_distinct(self):
        source = '# before\n' * 500
        for name in ('a.py', 'b.py'):
            (self.root / name).write_bytes(source.encode())
        self.solve('Inspect a.py and b.py.', [call(1, 'read', path='a.py'), call(2, 'read', path='b.py'),
                                             call(3, 'read', path='a.py', offset=1)],
                   [edit(4, 'a.py', source + '# after'), call(5, 'read', path='a.py')], 'Done')
        data = outputs(self.client.requests[-1])
        self.assertEqual([data[f'call_{i}']['text'] for i in (1, 2, 3, 5)],
                         [source, source, source[1:], source + '# after'])

    def test_second_output_is_required_even_on_the_last_turn(self):
        for task in ('Write left.json. Write right.json.', 'Write left.json and right.json.',
                     'Сохрани файлы "left.json" и "right.json".', 'Read input.txt. Save left.json, right.json.'):
            with self.subTest(task=task):
                self.ws = Workspace(self.root)
                result = self.solve(task, [edit(1, 'left.json', '[]', check="assert open('left.json').read()=='[]'")],
                                    'Done')
                self.assertEqual(result['verification'], 'failed')
                self.assertEqual(result['contract_issue'], 'missing requested file: right.json')
                self.assertEqual(result['checks']['passed'], 1)
                self.assertIn('still absent: ["right.json"]', self.client.requests[-1]['instructions'])

    def test_missing_output_can_be_repaired_with_budget(self):
        result = self.solve('Write left.json and right.json.',
                            [edit(1, 'left.json', '[]', check="assert open('left.json').read()=='[]'")],
                            'Done', [edit(2, 'right.json', '[1]', check="assert open('right.json').read()=='[1]'")],
                            'Both staged')
        self.assertEqual(result['verification'], 'passed')
        self.assertIn('right.json', self.client.requests[2]['instructions'])
        self.assertEqual(result['checks']['passed'], 2)

    def test_quoted_or_conditional_examples_cannot_require_a_file(self):
        for task in ('Explain "Write sample.json."', 'Optionally write sample.json.',
                     'Examples\n~~~txt\nWrite sample.json.\n~~~', 'Write sample.json if necessary.',
                     'Создай sample.json по желанию.', 'Do not create sample.json.',
                     'Would you write sample.json?', 'Write sample.json or other.json.'):
            with self.subTest(task=task):
                self.assertEqual(agent._outputs(self.ws, task), ())
                self.assertIsNone(agent._missing_file(self.ws, task))

    def test_failed_edit_cannot_inherit_a_pass_from_old_source(self):
        (self.root / 'price.py').write_bytes(b'FEE = 1')
        original = "from price import FEE\nassert FEE == 1"
        result = self.solve('Update price.py.', [call(1, 'check', code=original),
                                                   edit(2, 'price.py', 'FEE = 2', 'FEE = 0')],
                            [call(3, 'read', path='price.py'), call(4, 'check', code=original)], 'Done')
        self.assertFalse(result['verified'])
        self.assertEqual(result['verification'], 'failed')
        self.assertIn('edit failed', result['contract_issue'])
        self.assertIn('last edit failed', self.client.requests[-1]['instructions'])
        self.assertEqual(self.ws.changes(), [])

    def test_repaired_edit_can_be_verified(self):
        (self.root / 'price.py').write_bytes(b'FEE = 1')
        result = self.solve('Update price.py.', [call(1, 'check', code='from price import FEE\nassert FEE > 0'),
                                                   edit(2, 'price.py', 'FEE = 2', 'FEE = 0')],
                            'Done', [edit(3, 'price.py', 'FEE = 2', 'FEE = 1',
                                          check='from price import FEE\nassert FEE == 2')], 'Fixed')
        self.assertEqual(result['verification'], 'passed')
        self.assertEqual(result['checks']['passed'], 2)
        self.assertNotIn('contract_issue', result)

    def test_review_keeps_bounded_navigation_for_recent_unchanged_callers(self):
        for i in range(18):
            (self.root / f'caller_{i}.py').write_bytes(b'# private source\n' * 16)
        self.solve('Stage two configuration files.',
                   [call(i, 'read', path=f'caller_{i}.py', offset=i) for i in range(1, 11)],
                   [edit(11, 'left.py', 'N = 1'), edit(12, 'right.py', 'N = 2', check='assert True')],
                   'Done', 'Done')
        item = self.client.requests[2]['input'][0]['content']
        self.assertIn('Current staged snapshot', item)
        self.assertNotIn('private source', item)
        snapshot = json.loads(item.split('\n', 1)[1])
        self.assertEqual(snapshot['related'], [dict(path=f'caller_{i}.py', read_offset=i) for i in range(10, 5, -1)])

    def test_review_cannot_repin_a_concurrent_disk_save(self):
        caller = self.root / 'caller.py'
        caller.write_bytes(b'NUMBER = 1')

        def save(event):
            if event['kind'] == 'review':
                caller.write_bytes(b'NUMBER = 2')

        client = Script([edit(1, 'left.py', 'N = 1'), edit(2, 'right.py', 'N = 2')],
                        [edit(3, 'caller.py', 'NUMBER = 3')], 'Report')
        agent.solve(self.ws, 'Update both files.', client=client, execute=True, emit=save, limit=3)
        self.assertIn('changed since read', outputs(client.requests[-1])['call_3']['error'])
        self.assertFalse(self.ws.staged('caller.py'))
        self.assertEqual(caller.read_bytes(), b'NUMBER = 2')

    def test_literal_checks_expose_conflicts_without_choosing_a_winner(self):
        task = 'Create rates.py. Implement the following function.\ndef fee(price, tax=2):\nAdd price and tax.'
        passing = 'from rates import fee as f\nassert f(7)==9'
        failing = 'import rates as r\nassert 14 == r.fee(tax=2,price=7)'
        result = self.solve(task, [edit(1, 'rates.py', 'def fee(price, tax=2): return price+tax', check=passing)],
                            [call(2, 'check', code=failing)], 'Report')
        request = self.client.requests[-1]
        item, = (i['content'] for i in request['input'] if i.get('content', '').startswith('Conflicting check'))
        self.assertEqual(json.loads(item.split('\n', 1)[1]),
                         [dict(call='fee(tax=2, price=7)', passing_expected='9', failing_expected='14')])
        self.assertIn('may still be wrong', request['instructions'])
        self.assertEqual(result['verification'], 'failed')
        self.assertEqual((result['checks']['passed'], result['checks']['failed']), (1, 1))

    def test_later_calls_rebindings_and_stateful_contracts_are_not_equated(self):
        task = 'Create rates.py. Implement this function.\ndef fee(price, tax=2):\nAdd price and tax.'
        passing = 'from rates import fee\nassert fee(7)==9'
        for qualifier, failing in [('', 'assert fee(8)==10\nassert fee(7)==8'),
                                   ('', 'fee = abs\nassert fee(7)==8'),
                                   ('', 'assert fee(True)==8'),
                                   ('This function is stateful.', 'assert fee(7)==8')]:
            with self.subTest(condition=qualifier, failing=failing):
                self.ws = Workspace(self.root)
                self.solve(task + '\n' + qualifier,
                           [edit(1, 'rates.py', 'def fee(price, tax=2): return price+tax', check=passing)],
                           [call(2, 'check', code='from rates import fee\n' + failing)], 'Report')
                self.assertNotIn('Conflicting check expectations', str(self.client.requests[-1]))

    def test_conflicts_are_also_shown_for_an_existing_declared_function(self):
        (self.root / 'rates.py').write_bytes(b'def fee(price, tax=2): return price + tax')
        task = 'Update rates.py. Implement the following function.\ndef fee(price, tax=2):\nAdd price and tax.'
        self.solve(task, [call(1, 'check', code='from rates import fee\nassert fee(7)==9'),
                          call(2, 'check', code='from rates import fee\nassert fee(7,2)==14')], 'Unresolved')
        self.assertIn('Conflicting check expectations', str(self.client.requests[-1]))

    def test_invalid_manual_json_output_is_not_staged_or_verified(self):
        for invalid in ('[1,]', '{"x":NaN}', 'truncated'):
            with self.subTest(invalid=invalid):
                result = self.solve('Calculate totals. Write result.json.',
                                    [edit(1, 'result.json', invalid, check='assert True')], 'Done')
                self.assertFalse(result['verified'])
                self.assertNotIn('checks', result)
                self.assertFalse(self.ws.staged('result.json'))
                self.assertIn('error', outputs(self.client.requests[-1])['call_1'])

    def test_automatic_reruns_reserve_time_for_an_honest_final_answer(self):
        now, budgets = 0.0, []
        real_check = self.ws.check

        def timed_check(code, timeout, **options):
            nonlocal now
            budgets.append(timeout)
            result = real_check(code, timeout, **options)
            if len(budgets) == 3:
                now = 15.0  # Five seconds remain for both reruns and reporting.
            elif len(budgets) == 4:
                now += timeout
            return result

        client = Script([call(1, 'check', code='assert 1'), call(2, 'check', code='assert 2')],
                        [edit(3, 'value.py', 'X = 1', check='from value import X\nassert X == 1')], 'Partial')
        with patch.object(agent, 'monotonic', lambda: now), patch.object(self.ws, 'check', timed_check):
            result = agent.solve(self.ws, 'Add the value.', execute=True, client=client, limit=3, seconds=20)
        self.assertEqual(budgets, [10.0, 10.0, 10.0, 2.0])
        self.assertEqual(client.timeouts[-1], 3.0)
        self.assertEqual(outputs(client.requests[-1])['call_3']['check']['stale_checks'], 1)
        self.assertEqual(result['verification'], 'stale')
        self.assertEqual((result['checks']['passed'], result['checks']['stale']), (2, 1))
