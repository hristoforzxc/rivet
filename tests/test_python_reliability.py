"""Synthetic Python repairs. No external data or model requests."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent
from test_agent import Script, call, edit


# Declaration, rule, two candidate expressions, two examples and a separate scoring oracle.
PROBLEMS = {
    'shift': ('n, *, amount=2', 'Add amount to n.', 'abs(n) + amount', 'n + amount',
              (('shift(3, amount=2)', '5'), ('shift(-5, amount=2)', '-3')),
              'for n in range(-7, 8):\n'
              '    assert shift(n)==n+2\n'
              '    for k in (-2,0,7): assert shift(n, amount=k)-n==k'),
    'prefix': ('words, *, count=2', 'Take the first count words in their original order.',
               'sorted(words)[:count]', 'words[:count]',
               (("prefix([1,2,3], count=2)", '[1,2]'), ('prefix([3,1], count=1)', '[3]')),
               'for seq in ([], [3,1,2], [4,3,3,5]):\n'
               '    assert prefix(seq)==seq[:2]\n'
               '    for k in range(6): assert prefix(seq, count=k)==[v for i,v in enumerate(seq) if i<k]'),
    'combine': ("items, *, sep='-'", 'Join all items with sep, preserving empty strings.',
                'sep.join(filter(None,items))', 'sep.join(items)',
                (("combine(['hi','bye'], sep='.')", "'hi.bye'"), ("combine(['','a',''], sep='.')", "'.a.'")),
                "assert combine([])=='' and combine(['',''])=='-'\n"
                "for sep in ('','::',' '): assert combine(['x','','y'],sep=sep)=='x'+sep*2+'y'"),
}

VARIANTS = ('signature', 'notes_only', 'unrelated', 'reverted', 'unimported', 'bad_dependency',
            'second_example', 'empty', 'second_check', 'second_suite')
CONTROLS = ('correct', 'dependency', 'conflict', 'unchanged_error')


def run_case(version, mode, name):
    """A script offers a premature final after each draft. Repairs require feedback."""
    params, rule, partial, complete, samples, oracle = PROBLEMS[name]
    header = 'def ' + name + '(' + params + '):'
    task = 'Fix rules.py. Implement this exact public signature.\n' + header + '\n' + rule
    if mode not in ('signature', 'notes_only', 'second_check', 'second_suite'):
        task += ''.join('\n' + expr + ' -> ' + expected for expr, expected in samples)
    subject = 'from rules import ' + name + '\n'
    a, b = [subject + 'assert ' + expr + ' == ' + expected for expr, expected in samples]
    base = header + '\n    raise NotImplementedError\n'
    target = 'helper.py' if mode.endswith('dependency') else 'rules.py'
    def draft(index, expr, check, *, declaration=header):
        return edit(index, target, declaration + '\n    return ' + expr + '\n', check=check)

    first = [draft(1, 'None', 'import rules')]
    next_steps = [[draft(6, complete, b)]]
    if mode == 'signature':
        first = [draft(1, complete, a, declaration=header.replace('*, ', ''))]
    elif mode in ('notes_only', 'unrelated', 'unimported', 'reverted'):
        first = [edit(3, 'notes.txt', 'notes', check='assert True' if mode == 'unimported' else 'import rules')]
        if mode == 'reverted':
            first[:0] = [draft(1, partial, None), edit(2, target, base)]
    elif mode in ('second_example', 'empty', 'second_suite', 'unchanged_error'):
        if mode == 'empty':
            first = [call(1, 'read', path=target)]
        next_steps.insert(0, [draft(4, partial, a)] if mode != 'unchanged_error' else [draft(4, 'False', 'import rules')])
    elif mode == 'second_check':
        first = [draft(1, 'None', a)]
        next_steps.insert(0, [draft(4, partial, a), call(5, 'check', code=b)])
    elif mode == 'bad_dependency':
        first = [draft(1, partial, a)]
    elif mode in ('correct', 'dependency', 'conflict'):
        first = [draft(1, complete, a if mode != 'conflict' else subject+'assert '+samples[0][0]+' == None')]
        next_steps = []
    else:
        raise ValueError(mode)

    proposed_final = False
    actions = []
    def decide(body):
        nonlocal proposed_final
        if 'edit' not in {t['name'] for t in body['tools']}:
            actions.append('blind')
            return 'SKIP'
        if body.get('tool_choice') == 'none' or not proposed_final:
            proposed_final = True
            return 'Done'
        instructions = body['instructions']
        feedback = ('signature check:', 'public examples have not run', 'No net change', 'No Python implementation',
                    'did not pass', 'suite failed', 'Diagnose the failure')
        if not next_steps or not any(text in instructions for text in feedback):
            return 'Report remaining issues'
        actions.append('repair')
        proposed_final = False
        return next_steps.pop(0)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/target).write_bytes(base.encode())
        if target != 'rules.py':
            (root/'rules.py').write_bytes(('from helper import ' + name + '\n').encode())
        if mode == 'second_suite':
            suite = 'import unittest\n' + subject + 'class Cases(unittest.TestCase):\n'
            for i, (expr, expected) in enumerate(samples):
                suite += f'    def test_{i}(self): self.assertEqual({expr}, {expected})\n'
            (root/'test_rules.py').write_bytes(suite.encode())
        workspace = version.Workspace(root)
        client = Script(first, *([decide]*10))
        events = []
        with patch.object(workspace, 'check', wraps=workspace.check) as runner:
            result = version.solve(workspace, task, client=client, execute=True, suite=mode == 'second_suite',
                                   expect_edits=True, emit=events.append, limit=10)
        score = (subject + 'import inspect\ndef reference(' + params + '): pass\n'
                 'assert inspect.signature(' + name + ')==inspect.signature(reference)\n' + oracle)
        correct = workspace.check(score, verify=True)['ok']
        assert (root/target).read_bytes() == base.encode()
        return dict(correct=correct, calls=len(client.requests), executions=runner.call_count, actions=actions,
                    verification=result['verification'], verified=result['verified'],
                    failed=result.get('checks', {}).get('failed', 0),
                    examples=sum(e['kind'] == 'public_examples' for e in events),
                    changed=sorted(workspace.staged_versions()))


class PythonReliability(unittest.TestCase):
    def test_bounded_repairs_and_controls(self):
        for mode in VARIANTS + CONTROLS:
            with self.subTest(mode=mode):
                row = run_case(agent, mode, 'shift')
                self.assertEqual(row['correct'], mode != 'unchanged_error', row)
                self.assertEqual(row['verified'], mode not in ('conflict', 'unchanged_error'), row)
                self.assertLessEqual(row['calls'], 6)
                if mode.endswith('dependency'):
                    self.assertEqual(row['changed'], ['helper.py'])
                if mode == 'unchanged_error':
                    self.assertEqual(row['calls'], 4)
                if mode == 'conflict':
                    self.assertEqual(row['failed'], 1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workspace = agent.Workspace(self.root)
        self.task = 'Fix rules.py. Implement this function.\ndef f(x, *, k=2):\nf(3) -> 5'
        self.good = 'def f(x, *, k=2): return x+k'
        self.bad = 'def f(x, *, k=2): return x-k'
        (self.root/'rules.py').write_bytes(self.bad.encode())

    def test_unrelated_check_cannot_certify_skipped_examples_or_import_the_module(self):
        for check in ('assert True', 'if False:\n    import rules', 'print("import rules")',
                      'from collections import deque', 'import rules\nassert False'):
            with self.subTest(check=check):
                client = Script([edit(1, 'notes.txt', 'done', check=check)], 'Done')
                ws = agent.Workspace(self.root)
                with patch.object(ws, 'check', wraps=ws.check) as runner:
                    result = agent.solve(ws, self.task, client=client, execute=True, limit=2)
                self.assertEqual(runner.call_count, 1)
                self.assertNotIn('public_examples', result)
                self.assertFalse(result['verified'])
                self.assertIn('public examples have not run', client.requests[-1]['instructions'])

    def test_no_execution_or_retry_for_ambiguous_method_and_advisory_requests(self):
        for task in ('Fix rules.py. Implement this class method.\n    def f(x):',
                     'Fix rules.py. Implement this function.\nclass A:\n    def f(x):',
                     'Fix rules.py. Implement the following.\ndef f(self, x):',
                     'Fix rules.py. Implement this nested helper.\ndef f(x):',
                     'Fix rules.py. Implement the new API. The old signature was\ndef f(x):',
                     'Explain how to fix rules.py. Implement the function.\ndef f(x):',
                     'Fix rules.py. Implement the function.\ndef f(x):\nRead-only.',
                     'Fix rules.py. Implement the function.\ndef f(x):\nUpdate callers.py too.'):
            with self.subTest(task=task):
                self.assertIsNone(agent._repair_api(task))
                client = Script([edit(1, 'rules.py', 'class A:\n    def f(x): return x')], 'Done')
                ws = agent.Workspace(self.root)
                with patch.object(ws, 'check', side_effect=AssertionError('execution disabled')):
                    result = agent.solve(ws, task, client=client, limit=5)
                self.assertEqual(result['calls'], 2)
                self.assertNotIn('contract_issue', result)

    def test_repair_contract_is_static_and_accepts_a_bom(self):
        wrong = 'def f(x, k=3): return x+k'
        client = Script([edit(1, 'rules.py', wrong)], 'Done',
                        [edit(2, 'rules.py', '\ufeff' + self.good)], 'Fixed')
        with patch.object(self.workspace, 'check', side_effect=AssertionError('execution disabled')):
            result = agent.solve(self.workspace, self.task, client=client, limit=4)
        self.assertIn('signature check', client.requests[1]['instructions'])
        self.assertEqual(result['verification'], 'disabled')
        self.assertEqual(result['calls'], 4)
        self.assertNotIn('contract_issue', result)

    def test_notes_or_tests_only_cannot_hide_a_missing_implementation_without_examples(self):
        task = self.task.split('\nf(3)')[0]
        for path in ('notes.txt', 'tests/test_rules.py', 'rules_test.py'):
            with self.subTest(path=path):
                ws = agent.Workspace(self.root)
                ws.write('existing.py', 'old = 1')
                client = Script([edit(1, path, '# done', check='import rules')], 'Done')
                result = agent.solve(ws, task, client=client, execute=True, expect_edits=True, limit=2)
                self.assertFalse(result['verified'])
                self.assertIn('implementation', result['contract_issue'])

    def test_a_configuration_only_repair_can_be_proved_by_a_behavioral_assertion(self):
        source = 'from pathlib import Path\ndef f(x, *, k=2): return x+k*int(Path("sign.txt").read_text())'
        (self.root/'rules.py').write_text(source, 'utf-8')
        (self.root/'sign.txt').write_bytes(b'-1')
        task = self.task.split('\nf(3)')[0]
        client = Script([edit(1, 'sign.txt', '1', check='import rules as r\nassert r.f(8)==10')], 'Done')
        result = agent.solve(self.workspace, task, client=client, execute=True, expect_edits=True)
        self.assertTrue(result['verified'])
        self.assertEqual(result['calls'], 2)
        self.assertEqual(list(self.workspace.staged_versions()), ['sign.txt'])

    def test_repeated_repair_respects_refusal_budget_and_failed_guesses(self):
        refusal = [dict(type='message', content=[dict(type='refusal', refusal='Cannot proceed')])]
        for limit, terminal in ((5, 'Done'), (10, refusal)):
            with self.subTest(limit=limit):
                client = Script([edit(1, 'rules.py', 'def f(x): return x')], 'Done',
                                [edit(2, 'rules.py', self.bad+'+1', check='import rules')], terminal)
                result = agent.solve(agent.Workspace(self.root), self.task, client=client, execute=True, limit=limit)
                self.assertEqual(result['calls'], 4)
                self.assertFalse(result['verified'])
        # A failed check contradicting the supplied example cannot unlock a second repair.
        client = Script([edit(1, 'rules.py', 'def f(x): return x')], 'Done',
                        [edit(2, 'rules.py', self.good, check='from rules import f\nassert f(3)==4')], 'Report')
        result = agent.solve(self.workspace, self.task, client=client, execute=True)
        self.assertEqual((result['calls'], result['checks']['failed']), (4, 1))
        self.assertEqual(self.workspace.read('rules.py'), self.good)
        self.assertFalse(result['verified'])

    def test_two_repairs_are_an_absolute_cap(self):
        task = self.task + '\nf(-3) -> -1\nf(0) -> 2'
        client = Script([edit(1, 'rules.py', 'def f(x): return x')], 'Done',
                        [edit(2, 'rules.py', self.bad+'+1', check='import rules')], 'Done',
                        [edit(3, 'rules.py', 'def f(x, *, k=2): return abs(x)+k', check='import rules')], 'Done')
        result = agent.solve(self.workspace, task, client=client, execute=True)
        self.assertEqual(result['calls'], 6)
        self.assertEqual(result['public_examples']['passed'], 2)
        self.assertFalse(result['verified'])
