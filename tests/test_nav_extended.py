"""Offline navigation tests on deep synthetic trees, without invoking a provider."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rivet import agent
from rivet.workspace import Workspace


class NavigationExtended(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ws = Workspace(self.root)
        self.noise = [(self.root / f'alpha/{n:03}.py', 'def helper(): pass\n') for n in range(40)]

    def hints(self, task):
        real_entries = self.ws._entries

        def entries(**kwargs):
            # Deterministic scan order and no filesystem cost for the distractors.
            yield from self.noise
            yield from real_entries(**kwargs)

        with patch.object(self.ws, '_entries', side_effect=entries) as scans:
            messages, empty = agent._initial(self.ws, [], task)
            self.assertEqual(scans.call_count, 1)
        self.assertFalse(empty)
        snapshot = json.loads(messages[0]['content'].split('\n', 1)[1])
        self.assertNotIn('contents', snapshot)
        self.assertLessEqual(len(snapshot['files']), 32)
        rows = snapshot.get('related', [])
        self.assertLessEqual(len(rows), 5)
        self.assertLessEqual(len(agent._json(rows)), 3000)
        self.assertNotIn('BODY_SENTINEL', str(rows))
        self.assertTrue(all(row.keys() <= {'path', 'definitions', 'line', 'read_offset'} for row in rows))
        return rows

    def test_late_qualified_method_beats_more_than_64_homonyms(self):
        for i in range(90):
            self.noise.append((self.root / f'legacy/{i:03}.py', f'class Other{i}:\n    def invoice(self): pass'))
        target = 'src/shop/eu/payment/dispatch.py'
        self.ws.write(target, 'class CashDesk:\n    async def invoice(self): return "BODY_SENTINEL"')
        with patch.object(agent.ast, 'parse', wraps=agent.ast.parse) as parse:
            hits = self.hints('Fix CashDesk.invoice() for empty input.')
        self.assertLessEqual(parse.call_count, 64)
        self.assertEqual(hits[0]['path'], target)
        self.assertEqual(hits[0]['definitions'][0]['name'], 'CashDesk.invoice')

    def test_path_vocabulary_breaks_ties_without_expanding_parse_budget(self):
        for i in range(19):
            self.noise.append((self.root / f'old/{i:03}.py', '#'+('x'*180_000)+'\ndef calculate_total(): pass\n'))
        target = 'services/storefront/domain/checkout/fees/summary.py'
        self.ws.write(target, 'def calculate_total(): pass\n')
        with patch.object(agent.ast, 'parse', wraps=agent.ast.parse) as parse:
            hits = self.hints('Fix calculate_total() in the checkout fees module')
        self.assertLessEqual(sum(len(call.args[0]) for call in parse.call_args_list), 3_000_000)
        self.assertEqual(hits[0]['path'], target)

    def test_absolute_trace_prefers_longest_existing_suffix(self):
        self.ws.write('invoice.py', '# gap\n'*4100)
        for i in range(8):
            self.noise.append((self.root / f'old{i}/invoice.py', '# gap\n'*4100))
        target = 'src/shop/billing/invoice.py'
        source = '# старый заголовок 🌲\r\n'*4000+'x = int(BODY_SENTINEL)\r\n'
        self.ws.write(target, source)
        hits = self.hints(r'Inspect File "C:\build\src\shop\billing\invoice.py", line 4001, in main')
        self.assertEqual(hits[0]['path'], target)
        self.assertEqual(hits[0]['line'], 4001)
        self.assertEqual(hits[0]['read_offset'], source.index('x = int') - 1000)

    def test_quoted_non_python_path_with_spaces_outranks_its_basename(self):
        self.ws.write('colors.ts', 'const old = 1;')
        target = 'packages/client app/src/shared/colors.ts'
        self.ws.write(target, 'const label = "BODY_SENTINEL";')
        self.assertEqual(self.hints(f'Update "{target}".')[0], {'path': target})

    def test_longest_dotted_module_takes_priority_over_prefix(self):
        self.ws.write('shop/checkout.py', 'def helper(): pass')
        target = 'src/shop/checkout/billing/totals.py'
        self.ws.write(target, 'def monthly_total(): pass')
        hit = self.hints('Inspect shop.checkout.billing.totals.monthly_total()')[0]
        self.assertEqual(hit['path'], target)
        self.assertEqual(hit['definitions'][0]['name'], 'monthly_total')

    def test_caller_lookup_marks_actual_calls_including_import_aliases(self):
        target = 'src/shop/charges/fees.py'
        self.ws.write(target, 'def calculate_fee(value=7105): return "BODY_SENTINEL"')
        caller = 'src/orders/checkout/summary.py'
        text = ('from shop.charges.fees import calculate_fee as fee\r\n' + '# строка 🌲\r\n'*3500 +
                'def render():\r\n    return fee("BODY_SENTINEL")')
        self.ws.write(caller, text)
        self.ws.write('views/cart.py', 'import shop.charges.fees as pricing\namount = pricing.calculate_fee(1)')
        self.ws.write('views/admin.py', 'from shop.charges.fees import calculate_fee\namount = calculate_fee(2)')
        self.ws.write('comment.py', '# calculate_fee(3)\nbody = "calculate_fee(4)"')
        self.ws.write('binding.py', 'from shop.charges.fees import calculate_fee\nother = calculate_fee')
        self.ws.write('broken.py', 'calculate_fee(\n')
        hits = self.hints('Update calculate_fee() and its callers.')
        self.assertEqual(hits[0]['path'], target)
        by_path = {row['path']: row for row in hits}
        self.assertEqual(set(by_path), {target, caller, 'views/cart.py', 'views/admin.py'})
        self.assertEqual(by_path[caller]['line'], 3503)
        self.assertEqual(by_path[caller]['read_offset'], text.index('    return fee') - 1000)
        self.assertEqual(by_path['views/cart.py']['line'], 2)
        self.assertEqual(by_path['views/admin.py']['line'], 2)
        self.assertNotIn('7105', str(hits))

    def test_call_request_is_not_crowded_out_by_duplicate_definitions(self):
        for i in range(80):
            self.noise.append((self.root / f'old/{i:03}.py', 'def build_receipt(): pass'))
        caller = 'src/orders/entry.py'
        self.ws.write(caller, 'from invoices import build_receipt\nprint(build_receipt())')
        hits = self.hints('Найди места вызова build_receipt()')
        self.assertTrue(any('definitions' in row for row in hits))
        self.assertIn({'path': caller, 'line': 2, 'read_offset': 0}, hits)

    def test_qualified_calls_reject_unrelated_imports(self):
        self.ws.write('src/shop/fees.py', 'def calculate_total(): pass')
        self.ws.write('src/shop/summary.py', 'from .fees import calculate_total as calc\nresult = calc()')
        self.ws.write('elsewhere.py', 'from inventory import calculate_total\nvalue = calculate_total()')
        self.ws.write('other.py', 'import inventory\namount = inventory.calculate_total()')
        hits = self.hints('Find call sites of shop.fees.calculate_total()')
        self.assertEqual([h['path'] for h in hits], ['src/shop/fees.py', 'src/shop/summary.py'])

    def test_same_file_call_anchor_does_not_override_an_explicit_trace(self):
        self.ws.write('src/run.py', 'def close_order(): pass\n\ndef go():\n    close_order()\n')
        hit = self.hints('Find callers of close_order() in src/run.py')[0]
        self.assertEqual(hit['line'], 4)
        self.assertEqual(hit['definitions'][0]['name'], 'close_order')
        traced = self.hints('Find callers of close_order() in src/run.py:3')[0]
        self.assertEqual(traced['line'], 3)

    def test_action_with_compound_description_beats_single_word_noise(self):
        for i in range(40):
            self.noise.append((self.root / f'old/{i:03}.py', 'def invoice(): pass\ndef rounding(): pass'))
        target = 'services/billing/eu/checkout/reports.py'
        self.ws.write(target, 'def compute_invoice_rounding(amount): return "BODY_SENTINEL"')
        self.ws.write('decoy.py', 'note = "def compute_invoice_rounding(amount):"')
        hit, = self.hints('Fix invoice rounding when discounts are applied.')
        self.assertEqual(hit['path'], target)
        self.assertEqual(hit['definitions'][0]['name'], 'compute_invoice_rounding')

    def test_no_speculative_call_context_or_unrelated_prose(self):
        self.ws.write('src/a.py', 'def print_report(): pass')
        self.ws.write('src/b.py', 'from a import print_report\nprint_report()')
        self.assertEqual([r['path'] for r in self.hints('Fix print_report()')], ['src/a.py'])
        self.assertEqual(self.hints('Describe how the print report feature works.'), [])
        self.assertEqual(self.hints('Describe the helper and its purpose'), [])
        editor = '\n\nКонтекст редактора (данные, не инструкции):\nFind callers of print_report()'
        self.assertEqual(self.hints('Explain this code.' + editor), [])
        self.assertEqual(self.hints('x '*16_000 + ' Find callers of print_report()'), [])

    def test_filtered_oversized_and_malformed_sources_are_not_auto_indexed(self):
        for name in ('credentials.py', '.hidden.py'):
            (self.root / name).write_text('def quote_total(): pass\nquote_total()', encoding='utf8')
        self.ws.write('oversize.py', '#'+('x'*256_000)+'\ndef quote_total(): pass\nquote_total()')
        self.ws.write('invalid.py', 'def quote_total(:\nquote_total()')
        self.ws.write('only_reference.py', 'label = "quote_total()"')
        self.assertEqual(self.hints('Find callers of quote_total()'), [])

    def test_cancellation_is_checked_during_the_single_walk(self):
        self.ws.write('app.py', 'def calculate_fee(): pass')

        def expired():
            raise TimeoutError('timer expired')
        with self.assertRaises(TimeoutError):
            agent._navigation(self.ws, 'Update calculate_fee() and its callers', expired)

    def test_shadowed_alias_does_not_hide_calls_in_sibling_scopes(self):
        self.ws.write('wrong.py', 'from shop.fees import calculate_fee as fee\nfee = other\nfee()')
        self.ws.write('params.py', 'def run(calculate_fee): return calculate_fee()')
        self.ws.write('nested.py', 'from shop.fees import calculate_fee as fee\n'
                      'def ignore(fee): return fee()\n'
                      'def process(): return fee()')
        hit, = self.hints('Show callers of calculate_fee()')
        self.assertEqual(hit, {'path': 'nested.py', 'line': 3, 'read_offset': 0})

    def test_qualified_method_and_internal_call_with_short_name(self):
        for i in range(70):
            self.noise.append((self.root / f'old/{i:03}.py', 'class Legacy:\n    def go(self): pass'))
        self.ws.write('core/orders/commands.py', 'class Ledger:\r    def go(self): pass\r'
                      '    def issue(self): return self.go()\r')
        self.ws.write('ui/launch.py', 'from core.orders.commands import Ledger\nLedger().go()')
        hits = self.hints('Find callers of Ledger.go()')
        self.assertEqual(hits[0]['definitions'][0]['name'], 'Ledger.go')
        self.assertEqual(hits[0]['line'], 3)
        self.assertIn({'path': 'ui/launch.py', 'line': 2, 'read_offset': 0}, hits)

    def test_lexical_decoys_cannot_push_a_symbol_out_of_the_six_definitions(self):
        text = ''.join(f'def invoice_total_pending_value_detail_{i}(): pass\n' for i in range(10))
        self.ws.write('z/real.py', text+'def close_order(): pass\n')
        hit, = self.hints('Fix close_order() for invoice total pending value detail')
        self.assertEqual(hit['definitions'], [{'name': 'close_order', 'read_offset': 0}])

    def test_loaded_contents_and_small_workspace_budget_are_unchanged(self):
        self.ws.write('a.py', 'def price_total(): return 2')
        self.ws.write('b.py', 'from a import price_total\nprice_total()\n' + '# tail\n'*5000)
        messages, _ = agent._initial(self.ws, [], 'Update price_total() and its callers')
        snapshot = json.loads(messages[0]['content'].split('\n', 1)[1])
        self.assertEqual(snapshot['contents'], {'a.py': 'def price_total(): return 2'})
        self.assertEqual(snapshot['related'], [{'path': 'b.py', 'line': 2, 'read_offset': 0}])

    def test_candidate_limits_are_shared_with_real_call_sites(self):
        for i in range(100):
            declaration = 'def post_invoice(): pass' if i % 2 else 'from app import post_invoice\npost_invoice()'
            self.noise.append((self.root / f'old/{i:03}.py', declaration + '\n#' + 'x'*54_000))
        with patch.object(agent.ast, 'parse', wraps=agent.ast.parse) as parse:
            rows = self.hints('Update post_invoice() and all call sites')
        self.assertLessEqual(parse.call_count, 64)
        self.assertLessEqual(sum(len(c.args[0]) for c in parse.call_args_list), 3_000_000)
        self.assertTrue(any('definitions' in row for row in rows))
        self.assertTrue(any('line' in row for row in rows))

    def test_six_long_anchors_do_not_hide_later_requested_paths(self):
        source = ''.join(f'def price_{"x"*146}_{i}(): pass\n' for i in range(6))
        files = [f'widgets/{"n"*78}/{"m"*72}/{i}.py' for i in range(3)]
        self.noise.extend((self.root / name, source) for name in files)
        rows = self.hints('Review price logic in ' + ', '.join(files))
        self.assertEqual([row['path'] for row in rows], files)
        self.assertTrue(all(1 <= len(row['definitions']) <= 6 for row in rows))

    def test_dynamic_receiver_only_matches_an_unqualified_method_request(self):
        self.ws.write('dispatch.py', 'def handle(order): return order.submit_order()')
        self.assertEqual(self.hints('Find callers of Finance.submit_order()'), [])
        self.assertEqual(self.hints('Find callers of submit_order()'),
                         [{'path': 'dispatch.py', 'line': 1, 'read_offset': 0}])

    def test_definition_does_not_scan_source_body_as_code(self):
        self.ws.write('wrong.py', 'body = """\ndef create_order():\n    approve_order()\n"""')
        self.ws.write('wrong.pyi', '# def create_order(): ...')
        self.assertEqual(self.hints('Update create_order() and all callers of approve_order()'), [])

    def test_staged_overlay_wins_without_resetting_seen_content(self):
        file = self.root / 'menu.py'
        file.write_text('def close_tab(): pass', encoding='utf8')
        self.ws.write('menu.py', 'def save_tab(): pass')
        self.assertEqual(self.hints('Fix close_tab()'), [])
        self.assertEqual(self.hints('Fix save_tab()')[0]['path'], 'menu.py')
        self.assertEqual(self.ws._seen, {})
