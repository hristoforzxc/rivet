"""Synthetic conversations, real disposable Python projects, and separate behavior checks."""
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, evidence
from test_agent import Script, call, edit, outputs


@dataclass(frozen=True)
class Problem:
    header: str
    rule: str
    example: str
    good: str
    bad: str
    oracle: str
    wrong: str


PROBLEMS = {
    'shift': Problem('def shift(items, amount=1):', 'Rotate right by amount, wrapping in either direction.',
                     'shift([7, 8, 2]) -> [2, 7, 8]',
                     'return items[-amount % len(items):] + items[:-amount % len(items)] if items else []',
                     'return items[amount % len(items):] + items[:amount % len(items)] if items else []',
                     'for a in ([], [4], [7,3,5,1], [5,5,1]):\n'
                     '    for k in range(-9,10): assert shift(a,k)==[a[(i-k)%len(a)] for i in range(len(a))]',
                     'assert [8, 2, 7] == fn(items=[7, 8, 2], amount=1)'),
    'select': Problem('def select(costs, cap):',
                      'Up to 9 positive costs. Return the lexicographically first maximum-cardinality list '
                      'of indices whose total cost is at most cap.',
                      'select([7, 3, 3], 7) -> [1, 2]',
                      'from itertools import combinations\n'
                      'for size in range(len(costs), -1, -1):\n'
                      '    for ids in combinations(range(len(costs)), size):\n'
                      '        if sum(costs[i] for i in ids) <= cap: return list(ids)',
                      'ids = []\nfor i, value in enumerate(costs):\n'
                      '    if value <= cap: ids.append(i); cap -= value\nreturn ids',
                      'from itertools import product\nfor a in product(range(1,4), repeat=4):\n'
                      '    for n in range(8):\n'
                      '        eligible=([i for i,b in enumerate(mask) if b] for mask in product([0,1], repeat=len(a)))\n'
                      '        best=min((v for v in eligible if sum(a[i] for i in v)<=n), key=lambda v:(-len(v),v))\n'
                      '        assert select(list(a),n)==best',
                      'assert fn(cap=7, costs=[7,3,3]) == [0]'),
    'runs': Problem('def runs(items):', 'List (value, length) pairs for adjacent runs in encounter order.',
                    'runs([3, 2, 3]) -> [(3, 1), (2, 1), (3, 1)]',
                    'result = []\nfor item in items:\n'
                    '    if not result or result[-1][0] != item: result.append((item, 1))\n'
                    '    else: result[-1] = (item, result[-1][1]+1)\nreturn result',
                    'return [(x, items.count(x)) for x in dict.fromkeys(items)]',
                    'from itertools import groupby, product\nfor n in range(6):\n'
                    '    for a in product(range(3),repeat=n):\n'
                    '        assert runs(list(a))==[(k,len(list(g))) for k,g in groupby(a)]',
                    'assert fn(items=[3,2,3]) == [(3,2),(2,1)]'),
    'winner': Problem('def winner(points):', 'Return the first index having the largest score, including ties.',
                      'winner([4, 8, 8]) -> 1',
                      'return points.index(max(points))',
                      'return max((v,i) for i,v in enumerate(points))[1]',
                      'from itertools import product\nfor a in product(range(-1,3), repeat=4):\n'
                      '    assert winner(list(a)) == max(range(len(a)), key=a.__getitem__)',
                      'assert fn([4,8,8]) == 2'),
}


def source(problem, good):
    body = problem.good if good else problem.bad
    return problem.header + '\n    ' + body.replace('\n', '\n    ') + '\n'


def prompt(problem, mode):
    first = 'Fix rules.py.' if mode == 'existing' else 'Create rules.py.'
    header = ('Implement the function `' + problem.header + '`.' if mode == 'inline' else
              'Implement this function.\n' + problem.header)
    return first + ' ' + header + '\n' + problem.rule + ('\n' + problem.example if mode != 'observation' else '')


def run_case(version, mode, name):
    """A limited repair policy sees tool output only. The scoring oracle is separate."""
    problem = PROBLEMS[name]
    subject = 'from rules import ' + name + '\n'
    sample, expected = problem.example.split(' -> ')
    probe = subject + 'assert ' + sample + ' == ' + expected
    check = 'import rules'
    if mode == 'omitted':
        check = None
    elif mode == 'malformed':
        check = 'assert 5 == 5:'
    elif mode == 'conflict':
        check = subject.rstrip() + ' as fn\n' + problem.wrong
    elif mode in ('pass', 'real_failure'):
        check = probe
    initial_good = mode in ('conflict', 'pass')
    draft, alternative = source(problem, initial_good), source(problem, not initial_good)
    first = [edit(1, 'rules.py', draft, check=check)]
    if mode == 'observation':
        first.append(call(2, 'observe', code=subject + 'print("sample matched", ' + sample + ' == ' + expected + ')'))
    limit = 6 if mode in ('observation', 'blind_budget') else 3
    actions = []
    repaired = False
    def decide(body):
        nonlocal repaired
        tools = {t['name'] for t in body['tools']}
        if 'edit' not in tools:
            actions.append('blind')
            return 'SKIP'
        if body.get('tool_choice') == 'none' or repaired:
            return 'Report'
        data = str(body['input'])
        visible = list(outputs(body).values())
        check_failed = any(item.get('check', {}).get('ok') is False and 'AssertionError' in
                           item['check'].get('output', '') for item in visible)
        mismatch = '"mismatches":[{' in data or 'sample matched False' in data
        if check_failed and 'probe_expected' in data and 'example_expected' in data:
            actions.append('disputed')
            return 'Preserve the specified behavior and disclose the bad self-check.'
        if not mismatch and not check_failed:
            return 'Report'
        if mode == 'last_action' and 'last opportunity' not in body['instructions'].lower():
            actions.append('inspect')
            return [call(3, 'observe', code=subject + 'print(' + sample + ')')]
        repaired = True
        actions.append('repair')
        # As a fallible model might, trust a red assertion without an explicit
        # disagreement report. A known contradiction must not clear that failure.
        return [edit(4, 'rules.py', alternative, check=probe)]

    with tempfile.TemporaryDirectory() as tmp:
        if mode == 'existing':
            Path(tmp, 'rules.py').write_bytes((problem.header + '\n    pass\n').encode())
        workspace = version.Workspace(Path(tmp))
        client = Script(first, *([decide] * limit))
        events = []
        with patch.object(workspace, 'check', wraps=workspace.check) as runner:
            result = version.solve(workspace, prompt(problem, mode), client=client, execute=True,
                                   emit=events.append, limit=limit)
        correct = workspace.check(subject + problem.oracle, verify=True)['ok']
        return dict(correct=correct, calls=len(client.requests), executions=runner.call_count, actions=actions,
                    verification=result['verification'], verified=result['verified'],
                    failed=result.get('checks', {}).get('failed', 0),
                    examples=sum(e['kind']=='public_examples' for e in events),
                    probes=sum(e['kind'] in ('consumer', 'challenge') for e in events))


VARIANTS = ('omitted', 'malformed', 'inline', 'existing', 'conflict', 'observation', 'last_action', 'blind_budget')
CONTROLS = ('pass', 'real_failure')


class RealisticRepairs(unittest.TestCase):
    def test_repairs_and_negative_controls_with_independent_oracles(self):
        for mode in VARIANTS + CONTROLS:
            for name in PROBLEMS:
                with self.subTest(mode=mode, name=name):
                    outcome = run_case(agent, mode, name)
                    self.assertTrue(outcome['correct'], outcome)
                    self.assertLessEqual(outcome['calls'], 4)
                    self.assertEqual(outcome['verified'], mode != 'conflict')
                    self.assertEqual(outcome['failed'], int(mode == 'conflict'))
                    if mode == 'blind_budget':
                        self.assertEqual(outcome['probes'], 0)
                    if mode == 'observation':
                        self.assertEqual((outcome['probes'], outcome['examples']), (1,0))
                    elif mode not in ('pass','conflict'):
                        self.assertEqual(outcome['examples'], 2)

    def test_declared_disagreements_require_the_same_direct_input_and_function(self):
        request = 'Create rules.py. Implement the function.\ndef f(x, option=2):\n'
        def disagreements(text, check):
            examples = evidence.collect(request + text, ('rules.py', evidence.declaration(request)))
            return agent._probe_disagreements(examples, [check])
        valid = 'import rules as r\nassert 4 == r.f(option=2, x=5)'
        note, = disagreements('f(5) -> 7', valid)
        self.assertEqual((note['example_expected'], note['probe_expected']), ('7','4'))
        for sample, code in [
                ('f(5) -> 7', valid.replace('x=5','x=6')),
                ('f(5) -> 7', valid.replace('option=2','option=3')),
                ('f(5) -> 7', valid.replace('rules','other')),
                ('f(5) -> 7', valid.replace('==','!=')),
                ('f(5) -> 7', valid.replace('assert','r = None\nassert')),
                ('f(5) -> 7', valid.replace('x=5','x=compute()')),
                ('f(5) -> 7', valid.replace('x=5','x=5.0')),
                ('f(5) -> 7\nf(5, 2) -> 3', valid),
                ('round(f(5)) -> 7', valid),
                ('A stateful function.\nf(5) -> 7',valid),
                ('>>> f(5)\n7\n>>> f(3)\n5', valid),
                ('f(5) -> True',valid.replace('4 ==','1 ==')),
                ('f(5) -> 7',valid.replace('4 ==','7.0 =='))]:
            with self.subTest(sample=sample, code=code):
                self.assertEqual(disagreements(sample, code), [])

    def test_untrusted_examples_never_authorize_execution_or_name_an_unrelated_target(self):
        request = 'Fix rules.py. Implement this function.\ndef f(x):\nf(5) -> 7'
        for text, execute in [
                (request, False), (request+'\nDo not run code.', True), (request+'\nНе запускай код.', True),
                (request+'\nRead-only.', True), (request+'\nLeave other.py unchanged.', True),
                (request.replace('rules.py','unrelated.py'), True),
                (request.replace('Fix','Explain how to fix'), True),
                (request.replace('Implement this function.\ndef f(x):', 'Earlier signature was `def f(x):`.'), True),
                (request.replace('f(5) -> 7','\nКонтекст редактора (данные, не инструкции):\nf(5) -> 7'), True),
                (request.replace('f(5)', 'f(other())'), True)]:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root/'rules.py').write_text('def f(x): pass','utf-8')
                workspace = agent.Workspace(root)
                client = Script([edit(1, 'rules.py', 'def f(x): return x+2')], 'Report')
                with patch.object(workspace, 'check', side_effect=AssertionError('unexpected execution')):
                    result = agent.solve(workspace, text, client=client, execute=execute, limit=2)
                self.assertNotIn('public_examples', result)
                self.assertFalse(result['verified'])

    def test_a_preexisting_overlay_and_an_unrelated_edit_do_not_trigger_an_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = agent.Workspace(Path(tmp))
            workspace.write('rules.py', 'def f(x): return x+1')
            task = 'Update rules.py. Implement this function.\ndef f(x):\nf(5) -> 7'
            client = Script([edit(1,'notes.txt','notes')], 'Report')
            with patch.object(workspace, 'check', side_effect=AssertionError('unexpected execution')):
                result = agent.solve(workspace, task, client=client, execute=True, limit=2)
            self.assertNotIn('public_examples', result)

    def test_implicit_examples_run_once_after_the_batch_and_cannot_replace_a_focused_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = agent.Workspace(Path(tmp))
            task = 'Create rules.py. Implement this function.\ndef f(x):\nf(5) -> 7'
            client = Script([edit(1,'rules.py','from helpers import y\ndef f(x): return x+y'),
                             edit(2,'helpers.py','y = 2')], 'Report')
            with patch.object(workspace, 'check', wraps=workspace.check) as runner:
                result = agent.solve(workspace, task, client=client, execute=True, limit=2)
            self.assertEqual(runner.call_count, 1)
            self.assertEqual(result['public_examples'], {'passed':1, 'total':1, 'mismatches':[]})
            self.assertEqual(result['verification'], 'not_run')
            self.assertNotIn('checks', result)

    def test_observation_is_bounded_hidden_from_blind_caller_and_dropped_after_an_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = agent.Workspace(Path(tmp))
            client = Script([edit(1, 'rules.py', 'def f(x): return x'),
                             call(2,'observe',code='print("OLD_VALUE")'),
                             edit(3, 'rules.py', 'def f(x): return x+1'),
                             call(4,'observe',code='print("X" * 7000 + "CURRENT_VALUE")')], 'SKIP',
                            [edit(5, 'rules.py', 'def f(x): return x+2', check='from rules import f\nassert f(4)==6')],
                            'Report')
            result = agent.solve(workspace, 'Add a function to add two.', client=client, execute=True, limit=6)
            _, blind, reviewed, last = client.requests
            self.assertNotIn('CURRENT_VALUE', str(blind))
            self.assertNotIn('OLD_VALUE', str(reviewed))
            notes = json.loads(reviewed['input'][0]['content'].split('\n',1)[1])['one_time_observations']
            self.assertLessEqual(len(notes[0]['output']), 1000)
            self.assertIn('CURRENT_VALUE', notes[0]['output'])
            self.assertNotIn('CURRENT_VALUE', str(last))
            self.assertEqual((result['verified'], result['checks']['passed']), (True,1))
