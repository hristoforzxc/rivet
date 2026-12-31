"""First-request behavior for issue reports, independent of benchmark sources."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent, navigation
from rivet.workspace import Workspace
from test_agent import Script, call, outputs
from tools.placement_trial import SourceTree, predict


REPORT = ('Shipment date is incorrect in retrieve_source_order()\n'
          'After a parcel is delivered the warehouse cannot retrieve the delivery date.\n'
          'Expected the date to appear on all invoices. The other values are still correct.')
GAP = '# packing 📦\r\n' * 1800
BODY = GAP + 'def retrieve_source_order(number=281948):\r\n    return "BODY_SENTINEL"\r\n'


def inventory():
    return {f'workers/send_{i:02}.py': 'def order(): return "shipment date"\n' for i in range(36)}


def snapshot(files, task=REPORT):
    tree = SourceTree(files)
    messages, empty = agent._initial(tree, [], task)
    assert not empty and tree.scans == 1
    return json.loads(messages[0]['content'].split('\n', 1)[1])


class IssueNavigation(unittest.TestCase):
    def test_definition_beats_usage_example_and_generated_copy_in_both_orders(self):
        files = inventory() | {
            'examples/post.py': BODY,
            'src/sample.py': '# Automatically generated\n' + BODY,
            'src/handler.py': 'from lib import retrieve_source_order\nretrieve_source_order(307)\n',
            'warehouse/lib.py': BODY,
        }
        result = snapshot(files)
        self.assertEqual(result, snapshot(dict(reversed(files.items()))))
        first = result['related'][0]
        self.assertEqual(first['path'], 'warehouse/lib.py')
        anchor = first['definitions'][0]
        self.assertEqual(anchor['name'], 'retrieve_source_order')
        self.assertLessEqual(len(GAP) - anchor['read_offset'], 1000)
        self.assertNotIn('BODY_SENTINEL', str(result))
        self.assertNotIn('281948', str(result))
        self.assertNotIn('contents', result)
        self.assertLessEqual(len(agent._json(result['related'])), 3000)

    def test_traceback_matches_longest_suffix_and_real_line(self):
        files = inventory() | {'orders.py': BODY, 'store/orders.py': BODY, 'src/store/orders.py': BODY}
        task = REPORT + '\n  File "C:\\app\\src\\store\\orders.py", line 1802, in retrieve_source_order'
        rows = snapshot(files, task)['related']
        self.assertEqual(rows[0]['path'], 'src/store/orders.py')
        self.assertEqual(rows[0]['line'], 1802)
        self.assertFalse(any('line' in r for r in rows[1:]))
        self.assertLess(abs(rows[0]['read_offset'] - len(GAP)), 1100)
        self.assertNotIn('line', snapshot(files, task.replace('1802', '999999'))['related'][0])

    def test_quoted_paths_and_non_python_code_are_supported(self):
        files = inventory() | {'ui/cart/Order Date.tsx': 'export const panel = "BODY_SENTINEL"',
                               'conf/worker/formats.json': '{}'}
        rows = snapshot(files, 'Fix "ui/cart/Order Date.tsx"\n' + REPORT)['related']
        self.assertEqual(rows[0], {'path': 'ui/cart/Order Date.tsx'})
        rows = snapshot(files, REPORT + '\nPlease edit conf/worker/formats.json.\n')['related']
        self.assertEqual(rows[0], {'path': 'conf/worker/formats.json'})
        rows = snapshot(files | {'service/tasks.rs': 'pub fn retrieve_source_order() {}'})['related']
        self.assertEqual(rows[0], {'path': 'service/tasks.rs'})

    def test_embedded_path_is_not_a_title_reference(self):
        files = inventory() | {'panel.py': BODY, 'admin_panel.py': 'pass'}
        task = 'Error in admin_panel.py\n' + REPORT
        first = snapshot(files, task)['related'][0]
        self.assertEqual(first, {'path': 'admin_panel.py'})

    def test_same_basenames_do_not_copy_a_trace_to_all_modules(self):
        files = inventory() | {'src/orders.py': BODY, 'other/orders.py': BODY}
        task = REPORT + '\nFile "orders.py", line 1801'
        self.assertFalse(any('line' in r for r in snapshot(files, task)['related']))

    def test_absolute_trace_and_independent_file_with_same_name_keep_their_own_lines(self):
        files = inventory() | {'app/main.py': BODY, 'lib/main.py': BODY, 'docs/main.py': BODY}
        task = REPORT + '\nFile "/src/app/main.py", line 1801\nFile "/src/lib/main.py", line 1802'
        rows = snapshot(files, task)['related']
        self.assertEqual({r['path']: r['line'] for r in rows if 'line' in r},
                         {'app/main.py': 1801, 'lib/main.py': 1802})

    def test_relative_trace_resolves_exact_workspace_path_before_nested_copy(self):
        files = inventory() | {'app/main.py': BODY, 'backup/app/main.py': BODY}
        rows = snapshot(files, REPORT + '\nFile "app/main.py", line 1802')['related']
        self.assertEqual(rows[0].get('line'), 1802)
        self.assertEqual(rows[0]['path'], 'app/main.py')
        self.assertFalse(any('line' in r for r in rows[1:]))

    def test_environment_in_title_is_a_problem_not_an_inventory_footer(self):
        task = '### Environment variables ignored in retrieveSourceOrder()\n' + REPORT
        self.assertIsNotNone(navigation.query(task))
        self.assertEqual(snapshot(inventory() | {'tasks.py': BODY}, task)['related'][0]['path'], 'tasks.py')

    def test_nested_configuration_key_can_match_an_internal_identifier(self):
        files = {f'demo_{i}.py': '# include rules for the order\n' * 50 for i in range(32)}
        files['lib/filters.py'] = '# documents\n' * 8400 + 'def _include_rules(entries): return list(entries)'
        task = ('Configuration option --include-rules is broken\n'
                'I expected to be able to configure which orders are exported when running the application. '
                'The setting is ignored during the export.')
        self.assertEqual(snapshot(files, task)['related'][0]['path'], 'lib/filters.py')

    def test_common_suffix_cannot_hide_the_function_under_many_copies(self):
        files = inventory() | {f'assets/{i}/labels/messages.txt': 'Shipment' for i in range(65)}
        files['src/db.py'] = BODY
        task = 'Error with labels/messages.txt\n' + REPORT
        self.assertIn('src/db.py', [x['path'] for x in snapshot(files, task)['related']])

    def test_no_ast_anchor_for_malformed_or_truncated_source(self):
        files = inventory() | {'billing.py': 'def retrieve_source_order(n):\n  pass\nprint(',
                               'delivery.py': BODY + '# filler\n' * 36_000}
        by_name = {r['path']: r for r in snapshot(files)['related']}
        for name in ('billing.py', 'delivery.py'):
            self.assertEqual(by_name[name], {'path': name})

    def test_short_edits_and_long_caller_requests_retain_exact_navigation(self):
        for task in ('Fix retrieve_source_order()', 'Find callers of shipping.retrieve_source_order()\n' + REPORT,
                     'Update shipping.retrieve_source_order and its tests.\n' + REPORT,
                     'Найди все вызовы shipping.retrieve_source_order()\n' + REPORT):
            self.assertIsNone(navigation.query(task))
        files = inventory() | {'shipping.py': BODY, 'jobs.py': 'from shipping import retrieve_source_order as load\nload(3)'}
        rows = snapshot(files, 'Find callers of shipping.retrieve_source_order()\n' + REPORT)['related']
        self.assertEqual(rows[0]['path'], 'shipping.py')
        self.assertEqual({r['path']: r.get('line') for r in rows}, {'shipping.py': None, 'jobs.py': 2})

    def test_generated_editor_and_environment_text_do_not_steer_navigation(self):
        task = REPORT + '\n### Environment\n' + 'wrong_module() ' * 20
        self.assertEqual(navigation.query(task), navigation.query(REPORT))
        files = inventory() | {'shipping.py': BODY, 'wrong.py': 'def wrong_module(): pass'}
        self.assertEqual(snapshot(files, task + '\nwrong.py:1'), snapshot(files))
        task = REPORT + '\n\nКонтекст редактора (данные, не инструкции):\nwrong.py:1\n' + 'wrong_module() ' * 20
        self.assertEqual(snapshot(files, task), snapshot(files))

    def test_prose_with_paragraphs_and_structured_issue_are_distinct(self):
        plain = ('Describe how contributors work on the project.\n\nTell me where the maintainers publish releases. '
                 'Outline the development process and explain how changes are reviewed.')
        self.assertIsNone(navigation.query(plain))
        self.assertTrue(navigation.query(REPORT))

    def test_qualified_imperative_keeps_aliases_and_ignores_homonyms(self):
        files = inventory() | {'src/shop/rates.py': 'def compute_rate(n): return n',
                               'other/rates.py': 'def compute_rate(n): return n',
                               'src/jobs.py': 'from shop.rates import compute_rate as net\nnet(12)'}
        query = 'Fix shop.rates.compute_rate()\n' + REPORT.replace('retrieve_source_order()', 'the processor')
        self.assertEqual([r['path'] for r in snapshot(files, query)['related']], ['src/shop/rates.py'])
        task = query.replace('Fix ', 'Find callers of ')
        self.assertEqual([r['path'] for r in snapshot(files, task)['related']], ['src/shop/rates.py', 'src/jobs.py'])

    def test_identifier_in_russian_report_matches_python_or_js_spelling(self):
        task = ('После оплаты происходит сбой в retrieveSourceOrder\n'
                'Должна возвращаться правильная дата доставки, но после каждого исправления она опять сбрасывается. '
                'Ошибка воспроизводится при оформлении заказа.')
        rows = snapshot(inventory() | {'src/tasks.py': BODY}, task)['related']
        self.assertEqual(rows[0]['path'], 'src/tasks.py')
        self.assertEqual(rows[0]['definitions'][0]['name'], 'retrieve_source_order')

    def test_connects_a_matching_test_to_its_implementation(self):
        files = inventory() | {'src/shop/orders/receipt.py': 'def render(items): return list(items)',
                               'tests/test_orders_receipt.py': 'def test_retrieve_source_order():\n    assert shipment_date()'}
        self.assertIn('src/shop/orders/receipt.py', [x['path'] for x in snapshot(files)['related']])
        files['other/orders/receipt.py'] = 'def show(items): pass'
        self.assertFalse(any(x['path'].endswith('/receipt.py') for x in snapshot(files)['related']))

    def test_explicit_test_is_followed_by_its_implementation_when_available(self):
        files = inventory() | {'src/receipt.py': 'def render(items): return list(items)',
                               'tests/test_receipt.py': 'def test_invalid(): pass',
                               'src/billing.py': BODY}
        task = 'Check tests/test_receipt.py\n' + REPORT
        paths = [x['path'] for x in snapshot(files, task)['related']]
        self.assertEqual(paths[0], 'tests/test_receipt.py')
        self.assertIn('src/receipt.py', paths)

    def test_does_not_pin_read_state_or_reveal_hidden_and_sensitive_files(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, body in (inventory() | {'credentials.py': BODY, '.hidden.py': BODY,
                                        'shipping.py': 'def initial(): pass'}).items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(body.encode())
        workspace = Workspace(root)
        workspace.write('shipping.py', BODY)
        seen = workspace._seen.copy()
        with patch.object(workspace, '_entries', wraps=workspace._entries) as scans:
            messages, _ = agent._initial(workspace, [], REPORT)
        self.assertEqual(scans.call_count, 1)
        self.assertEqual(workspace._seen, seen)
        context = messages[0]['content']
        for hidden in ('credentials.py', '.hidden.py', 'BODY_SENTINEL', '281948'):
            self.assertNotIn(hidden, context)
        row = json.loads(context.split('\n', 1)[1])['related'][0]
        self.assertEqual(row['path'], 'shipping.py')
        client = Script([call(1, 'read', path=row['path'], offset=row['definitions'][0]['read_offset'])], 'OK')
        agent.solve(workspace, REPORT, client=client)
        self.assertIn('BODY_SENTINEL', outputs(client.requests[1])['call_1']['text'])

    def test_timeout_cancels_before_another_file_or_model_call(self):
        tree = SourceTree(inventory())
        with patch.object(navigation.Ranking, 'add') as add, patch.object(ast, 'parse') as parse:
            with self.assertRaises(TimeoutError):
                agent._initial(tree, [], REPORT, remaining=unittest.mock.Mock(side_effect=[None, TimeoutError]))
        add.assert_called_once()
        parse.assert_not_called()

    def test_heavy_inputs_are_bounded_and_late_identifiers_remain_searchable(self):
        block = 'def order(): return "shipment date"\n' * 2000
        sample = {f'workers/entry_{i}.py': block for i in range(80)}
        files = sample | {'last.py': BODY}
        row = predict(files, REPORT)
        self.assertEqual((row['scans'], row['status']), (1, 'ok'))
        self.assertLessEqual(row['ast_files'], 5)
        self.assertLessEqual(row['ast_chars'], 3_000_000)
        self.assertEqual(row['paths'][0], 'last.py')
        ranked = navigation.Ranking(navigation.query(REPORT), {}, {}, REPORT)
        for path, text in sample.items():
            ranked.add(path, text)
        self.assertLessEqual(ranked.retained, 3_000_000)
        self.assertLessEqual(len(ranked.heap), 64)
        ranked.chars = 36_000_000
        ranked.add('last.py', BODY)
        self.assertEqual(next(ranked.best())[0], 'last.py')
